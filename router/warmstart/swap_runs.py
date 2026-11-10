"""Counterfactual swap runs: per-subtask, per-tier correctness labels.

For every decomposed query in plans.jsonl:

  1. Reference run: every subtask on the reference (largest) tier. Score the
     terminal node's answer against the gold answer -> q_ref.
  2. Swaps: for each cheaper tier k and each subtask i, run i on k with its
     parents' reference results, re-run every descendant of i on the reference
     tier (they consume i's new output), and reuse the reference results of
     all other subtasks. Score the new final answer -> q[i][k].
     q[i][reference] = q_ref.
  3. Direct: the whole question as one call on each tier (query-level baseline).

label q[i][k] = 1 if the final answer is still correct with subtask i on tier k.

Writes <out> (one JSON line per query, appended as queries finish) and
<out>.meta.json (models, digests, settings, input hash, git commit). Resumable
like decompose_pool: finished qids are skipped, failed queries are retried on
the next run, and every model response is cached in --cache, so re-running a
half-finished query costs nothing. Adding a tier later: run with
`--swap-tiers <new> --out <new file>`; the reference calls come from the cache.

Line schema:
  {"qid", "source", "split", "scorer", "answer",
   "reference_tier": "large", "terminal_id": "s3",
   "nodes": [{"id", "depends_on", "descendants", "is_terminal"}],
   "reference": {"final", "q", "parsed", "calls": {sid: Call}},
   "swaps": {tier: {sid: {"final", "q", "parsed", "node_call": Call, "downstream": {sid: Call}}}},
   "direct": {tier: {"final", "q", "parsed", "call": Call}},
   "labels": {sid: {tier: 0|1}}}
  Call = {tier, model, output, answer, prompt_tokens, completion_tokens,
          latency_s, prefill_s, decode_s, truncated, cached}

Usage (from router/, Ollama serving the three tiers):
  python -m warmstart.swap_runs --limit 20 --out data/pilot/swaps.jsonl
  python -m warmstart.swap_runs --shard 0/5 --out data/swaps/shard0.jsonl --cache data/swaps/shard0.sqlite
  python -m warmstart.swap_runs --merge data/swaps/shard*.jsonl --out data/swaps.jsonl
  python -m warmstart.swap_runs --endpoints large=http://127.0.0.1:11434,small=http://127.0.0.1:11435,medium=http://127.0.0.1:11435
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import networkx as nx

from .decompose_pool import file_sha256, git_commit, read_jsonl, select
from .executor import (
    FORMAT_HINTS,
    MODEL_BY_TIER,
    STEP_HINT,
    SYSTEM_PROMPT,
    TIERS,
    CallCache,
    GenSettings,
    OllamaChat,
    direct_messages,
    execute_plan,
    plan_graph,
)
from .scoring import score

PINNED_SETTINGS = ("models", "gen", "prompt_sha256", "reference_tier", "swap_tiers", "direct_tiers")


# ---------------------------------------------------------------- one query


def run_query(row: dict, chat, reference: str, swap_tiers: list[str], direct_tiers: list[str]) -> dict:
    """All model calls for one query. Unscored: score_record() fills q / parsed / labels."""
    plan, scorer = row["plan"], row["scorer"]
    G = plan_graph(plan)
    order = list(nx.topological_sort(G))
    terminal = plan["terminal_id"]
    descendants = {sid: [d for d in order if d in nx.descendants(G, sid)] for sid in order}

    ref = execute_plan(plan, chat, dict.fromkeys(order, reference), scorer)
    swaps: dict[str, dict] = {}
    for tier in swap_tiers:
        swaps[tier] = {}
        for sid in order:
            fixed = {k: v for k, v in ref.items() if k != sid and k not in descendants[sid]}
            out = execute_plan(plan, chat, {**dict.fromkeys(order, reference), sid: tier}, scorer, fixed)
            swaps[tier][sid] = {
                "final": out[terminal].answer,
                "node_call": out[sid].to_dict(),
                "downstream": {d: out[d].to_dict() for d in descendants[sid]},
            }
    direct = {}
    for tier in direct_tiers:
        call = chat(tier, direct_messages(plan["query"], scorer))
        direct[tier] = {"final": call.answer, "call": call.to_dict()}

    return {
        "qid": row["qid"],
        "source": row["source"],
        "split": row["split"],
        "scorer": scorer,
        "answer": row["answer"],
        "reference_tier": reference,
        "terminal_id": terminal,
        "nodes": [{"id": sid, "depends_on": list(G.predecessors(sid)), "descendants": descendants[sid],
                   "is_terminal": sid == terminal} for sid in order],
        "reference": {"final": ref[terminal].answer, "calls": {sid: ref[sid].to_dict() for sid in order}},
        "swaps": swaps,
        "direct": direct,
    }


def score_record(rec: dict, query: str) -> dict:
    """Score every final answer in place and add the label table. Main thread only (math-verify)."""
    def judge(entry):
        result = score(rec["scorer"], rec["answer"], entry["final"], query)
        entry["q"], entry["parsed"] = int(bool(result)), result is not None

    judge(rec["reference"])
    for by_node in rec["swaps"].values():
        for entry in by_node.values():
            judge(entry)
    for entry in rec["direct"].values():
        judge(entry)
    q_ref, ref_tier = rec["reference"]["q"], rec["reference_tier"]
    rec["labels"] = {n["id"]: {**{t: rec["swaps"][t][n["id"]]["q"] for t in rec["swaps"]}, ref_tier: q_ref}
                     for n in rec["nodes"]}
    return rec


def iter_calls(rec: dict):
    yield from rec["reference"]["calls"].values()
    for by_node in rec["swaps"].values():
        for entry in by_node.values():
            yield entry["node_call"]
            yield from entry["downstream"].values()
    for entry in rec["direct"].values():
        yield entry["call"]


# ---------------------------------------------------------------- driver


def run(rows: list[dict], chat, out_path: Path, reference: str, swap_tiers: list[str],
        direct_tiers: list[str], workers: int, max_failures: int, log_every: int = 10) -> Counter:
    stats: Counter = Counter()
    start = time.perf_counter()
    with open(out_path, "a") as out, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_query, r, chat, reference, swap_tiers, direct_tiers): r for r in rows}
        for fut in as_completed(futures):
            row = futures[fut]
            try:
                rec = score_record(fut.result(), row["plan"]["query"])
            except Exception as e:  # server errors after retries; retried on the next run
                print(f"[failed] {row['qid']}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                stats["failed"] += 1
                if stats["failed"] >= max_failures:
                    print(f"[abort] {stats['failed']} failed queries; are the servers up?", file=sys.stderr, flush=True)
                    pool.shutdown(wait=False, cancel_futures=True)
                    break
                continue
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            stats["written"] += 1
            stats["ref_correct"] += rec["reference"]["q"]
            for labels in rec["labels"].values():
                stats["subtasks"] += 1
                stats["flips"] += any(q != rec["reference"]["q"] for q in labels.values())
            for c in iter_calls(rec):
                stats[f"calls_{c['tier']}"] += not c["cached"]
                stats["truncated"] += c["truncated"] and not c["cached"]
            n = stats["written"] + stats["failed"]
            if n % log_every == 0 or n == len(rows):
                rate = n / (time.perf_counter() - start)
                calls = " ".join(f"{t}={stats['calls_' + t]}" for t in TIERS if stats["calls_" + t])
                print(f"{n}/{len(rows)}  {rate * 60:.1f} q/min  eta {(len(rows) - n) / rate / 60:.0f} min  "
                      f"ref_acc={stats['ref_correct'] / max(stats['written'], 1):.2f}  "
                      f"flip_rate={stats['flips'] / max(stats['subtasks'], 1):.3f}  calls: {calls}  "
                      f"truncated={stats['truncated']} failed={stats['failed']}", flush=True)
    return stats


def parse_shard(text: str) -> tuple[int, int]:
    index, _, count = text.partition("/")
    index, count = int(index), int(count)
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError(f"shard must be i/n with 0 <= i < n, got {text!r}")
    return index, count


def in_shard(qid: str, shard: tuple[int, int]) -> bool:
    """Stable assignment by qid hash, so a resubmitted shard gets the same queries."""
    index, count = shard
    return int(hashlib.sha256(qid.encode()).hexdigest(), 16) % count == index


def merge(paths: list[Path], out: Path) -> int:
    """Concatenate shard outputs into one file, one line per qid."""
    seen, n = set(), 0
    with open(out, "w") as f:
        for path in paths:
            for rec in read_jsonl(path):
                if rec["qid"] not in seen:
                    seen.add(rec["qid"])
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
    return n


def parse_endpoints(text: str | None, tiers: list[str]) -> dict[str, str]:
    default = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
    default = default if default.startswith("http") else f"http://{default}"
    endpoints = dict.fromkeys(tiers, default)
    for part in (text or "").split(","):
        if part.strip():
            tier, _, url = part.partition("=")
            endpoints[tier.strip()] = url.strip()
    return endpoints


def run_settings(reference, swap_tiers, direct_tiers, gen: GenSettings) -> dict:
    prompts = json.dumps([SYSTEM_PROMPT, STEP_HINT, FORMAT_HINTS])
    return {
        "models": {t: MODEL_BY_TIER[t] for t in sorted({reference, *swap_tiers, *direct_tiers})},
        "gen": asdict(gen),
        "prompt_sha256": hashlib.sha256(prompts.encode()).hexdigest(),
        "reference_tier": reference,
        "swap_tiers": swap_tiers,
        "direct_tiers": direct_tiers,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plans", type=Path, default=Path("data/plans.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/swaps.jsonl"))
    ap.add_argument("--cache", type=Path, default=Path("data/swap_cache.sqlite"))
    ap.add_argument("--endpoints", help="tier=url,... (default: $OLLAMA_HOST or 127.0.0.1:11434 for every tier)")
    ap.add_argument("--reference", default="large", choices=TIERS)
    ap.add_argument("--swap-tiers", default="small,medium")
    ap.add_argument("--direct-tiers", default="small,medium,large")
    ap.add_argument("--max-tokens", type=int, default=GenSettings.max_tokens)
    ap.add_argument("--workers", type=int, default=16, help="queries in flight")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--splits")
    ap.add_argument("--sources")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=parse_shard, help="i/n: run only the i-th of n disjoint qid shards")
    ap.add_argument("--merge", nargs="+", type=Path, metavar="SHARD_FILE",
                    help="no model calls: concatenate shard outputs into --out and exit")
    ap.add_argument("--max-failures", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=600.0, help="per-request timeout in seconds")
    args = ap.parse_args(argv)

    if args.merge:
        print(f"merged {merge(args.merge, args.out)} queries into {args.out}")
        return 0

    swap_tiers = [t for t in args.swap_tiers.split(",") if t]
    direct_tiers = [t for t in args.direct_tiers.split(",") if t]
    for t in [*swap_tiers, *direct_tiers]:
        if t not in TIERS:
            raise SystemExit(f"unknown tier {t!r}; choose from {TIERS}")
    gen = GenSettings(max_tokens=args.max_tokens)
    settings = run_settings(args.reference, swap_tiers, direct_tiers, gen)

    plans = read_jsonl(args.plans)
    if not plans:
        raise SystemExit(f"{args.plans} is empty or missing; run `python -m warmstart.decompose_pool` first")
    if args.shard:
        plans = [p for p in plans if in_shard(p["qid"], args.shard)]
    done = {r["qid"] for r in read_jsonl(args.out)}
    meta_path = args.out.with_name(args.out.name + ".meta.json")
    if done and meta_path.exists():
        old = json.loads(meta_path.read_text())["settings"]
        diff = {k: (old.get(k), settings[k]) for k in PINNED_SETTINGS if old.get(k) != settings[k]}
        if diff:
            raise SystemExit(f"{meta_path} was written with different settings {diff}; use a new --out")

    rows = select(plans, done, set(args.splits.split(",")) if args.splits else None,
                  set(args.sources.split(",")) if args.sources else None, args.limit, args.seed)
    endpoints = parse_endpoints(args.endpoints, sorted({args.reference, *swap_tiers, *direct_tiers}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    chat = OllamaChat(endpoints, gen=gen, cache=CallCache(args.cache), timeout_s=args.timeout)
    print(f"{len(done)} already done, {len(rows)} to go; endpoints {endpoints}; {args.workers} workers", flush=True)

    meta_path.write_text(json.dumps({
        "settings": settings,
        "model_digests": chat.model_digests(),
        "endpoints": endpoints,
        "plans": str(args.plans),
        "plans_sha256": file_sha256(args.plans),
        "git_commit": git_commit(),
    }, indent=1) + "\n")

    stats = run(rows, chat, args.out, args.reference, swap_tiers, direct_tiers, args.workers, args.max_failures)
    print(f"wrote {stats['written']} queries ({stats['subtasks']} subtasks, flip rate "
          f"{stats['flips'] / max(stats['subtasks'], 1):.3f}), {stats['failed']} failed; "
          f"{len(read_jsonl(args.out))} queries in {args.out}")
    return 1 if stats["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
