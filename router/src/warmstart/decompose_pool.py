"""Decompose every pool query once with the DecompRoute decomposer.

Reads the pool written by build_pool.py, calls decomposer.Decomposer on each
query (the same planner, prompt and settings used at runtime) and writes:

  <out>             one line per query (schema below), appended as results arrive
  <out>.meta.json   planner settings, prompt hash, pool hash and git commit

The run is resumable: qids already in <out> are skipped, so a killed job can be
resubmitted as is. Resuming with different planner settings is refused (pass a
new --out instead). Queries whose planner calls all failed at the transport
level (server down, timeout) are not written and get retried on the next run.
Planner output that can't be parsed or repaired is written: the decomposer then
falls back to a single-node plan, and that is the plan used downstream.

Line schema:
  {"qid": "gsm8k-00035", "source": "gsm8k", "split": "fit", "task_format": "open",
   "scorer": "numeric", "answer": "36", "n_subtasks": 4, "is_fallback": false,
   "repairs": [...], "prompt_tokens": 1300, "completion_tokens": 420, "latency_s": 3.1,
   "plan": {...decomposer Plan...}, "calls": [{...decomposer CallLog...}]}

Usage (from router/, with an OpenAI-compatible server running):
  python -m warmstart.decompose_pool --limit 50 --out data/pilot/plans.jsonl
  python -m warmstart.decompose_pool --workers 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from decomposer import DecompositionResult, Decomposer, DecomposerConfig
from decomposer.prompts import build_messages

# Settings that change the plans. Resuming into an output written with
# different values would mix two planners in one file.
PINNED_SETTINGS = ("model", "temperature", "retry_temperature", "max_tokens", "max_subtasks",
                   "max_attempts", "prompt_sha256")


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file, skipping a truncated last line left by a killed run."""
    if not path.exists():
        return []
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def planner_settings(cfg: DecomposerConfig) -> dict:
    # Hash the prompt with a placeholder query: it covers the system prompt,
    # the few-shot examples and the user template.
    prompt = json.dumps(build_messages("<query>", cfg.max_subtasks))
    return {
        "model": cfg.model,
        "base_url": cfg.base_url,
        "temperature": cfg.temperature,
        "retry_temperature": cfg.retry_temperature,
        "max_tokens": cfg.max_tokens,
        "max_subtasks": cfg.max_subtasks,
        "max_attempts": cfg.max_attempts,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }


def check_meta(meta_path: Path, settings: dict, resuming: bool) -> None:
    if not (resuming and meta_path.exists()):
        return
    old = json.loads(meta_path.read_text())["planner"]
    diff = {k: (old.get(k), settings[k]) for k in PINNED_SETTINGS if old.get(k) != settings[k]}
    if diff:
        raise SystemExit(f"{meta_path} was written with different planner settings {diff}; "
                         "use a new --out or delete the old output")


def is_transport_failure(result: DecompositionResult) -> bool:
    """Every planner call failed before returning any text (server down, timeout)."""
    return all(c.error and not c.raw_output for c in result.calls)


def make_record(item: dict, result: DecompositionResult) -> dict:
    plan = result.plan
    return {
        "qid": item["qid"],
        "source": item["source"],
        "split": item["split"],
        "task_format": item["task_format"],
        "scorer": item["scorer"],
        "answer": item["answer"],
        "n_subtasks": len(plan),
        "is_fallback": plan.is_fallback,
        "repairs": result.repairs,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "latency_s": round(result.latency_s, 3),
        "plan": plan.model_dump(mode="json"),
        "calls": [asdict(c) for c in result.calls],
    }


def select(pool: list[dict], done: set[str], splits: set[str] | None, sources: set[str] | None,
           limit: int | None, seed: int) -> list[dict]:
    """Pending items in a seeded shuffled order, so --limit gives a mixed-source sample."""
    items = [it for it in pool if it["qid"] not in done
             and (splits is None or it["split"] in splits)
             and (sources is None or it["source"] in sources)]
    random.Random(seed).shuffle(items)
    return items[:limit] if limit is not None else items


def run(items: list[dict], decomposer: Decomposer, out_path: Path, workers: int,
        max_failures: int, log_every: int = 25) -> Counter:
    stats: Counter = Counter()
    start = time.perf_counter()
    with open(out_path, "a") as out, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(decomposer.decompose, it["query"]): it for it in items}
        for fut in as_completed(futures):
            item = futures[fut]
            try:
                result = fut.result()
            except Exception as e:  # bug in plan building; keep going, retry on next run
                print(f"[error] {item['qid']}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                stats["failed"] += 1
                result = None
            if result is not None and is_transport_failure(result):
                print(f"[transport] {item['qid']}: {result.calls[-1].error}", file=sys.stderr, flush=True)
                stats["failed"] += 1
                result = None
            if result is not None:
                out.write(json.dumps(make_record(item, result), ensure_ascii=False) + "\n")
                out.flush()
                stats["written"] += 1
                stats["fallback"] += result.plan.is_fallback
                stats["repaired"] += bool(result.repairs) and not result.plan.is_fallback
                stats["subtasks"] += len(result.plan)
            if stats["failed"] >= max_failures:
                print(f"[abort] {stats['failed']} failed queries; is the server up?", file=sys.stderr, flush=True)
                pool.shutdown(wait=False, cancel_futures=True)
                break
            n = stats["written"] + stats["failed"]
            if n % log_every == 0 or n == len(items):
                rate = n / (time.perf_counter() - start)
                print(f"{n}/{len(items)}  {rate:.2f} q/s  eta {(len(items) - n) / rate / 60:.1f} min  "
                      f"fallback={stats['fallback']} repaired={stats['repaired']} failed={stats['failed']}",
                      flush=True)
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, default=Path("data/pool.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/plans.jsonl"))
    ap.add_argument("--workers", type=int, default=8, help="concurrent planner requests")
    ap.add_argument("--limit", type=int, help="decompose at most N pending queries (mixed sources)")
    ap.add_argument("--splits", help="comma-separated subset of fit,val,test")
    ap.add_argument("--sources", help="comma-separated subset of pool sources")
    ap.add_argument("--seed", type=int, default=0, help="order in which pending queries are run")
    ap.add_argument("--max-failures", type=int, default=50, help="abort after this many failed queries")
    ap.add_argument("--base-url", help="default: $DECOMP_BASE_URL or Ollama on localhost")
    ap.add_argument("--model", help="default: $DECOMP_MODEL or qwen2.5:3b")
    ap.add_argument("--max-subtasks", type=int)
    ap.add_argument("--timeout", type=float, help="per-request timeout in seconds")
    args = ap.parse_args(argv)

    cfg = DecomposerConfig()
    for name, value in (("base_url", args.base_url), ("model", args.model),
                        ("max_subtasks", args.max_subtasks), ("timeout_s", args.timeout)):
        if value is not None:
            setattr(cfg, name, value)

    pool = read_jsonl(args.pool)
    if not pool:
        raise SystemExit(f"{args.pool} is empty or missing; run `python -m warmstart.build_pool` first")
    done = {r["qid"] for r in read_jsonl(args.out)}
    meta_path = args.out.with_name(args.out.name + ".meta.json")
    settings = planner_settings(cfg)
    check_meta(meta_path, settings, resuming=bool(done))

    items = select(pool, done,
                   set(args.splits.split(",")) if args.splits else None,
                   set(args.sources.split(",")) if args.sources else None,
                   args.limit, args.seed)
    print(f"{len(done)} already decomposed, {len(items)} to go "
          f"({settings['model']} at {settings['base_url']}, {args.workers} workers)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({
        "planner": settings,
        "pool": str(args.pool),
        "pool_sha256": file_sha256(args.pool),
        "git_commit": git_commit(),
    }, indent=1) + "\n")

    stats = run(items, Decomposer(cfg), args.out, args.workers, args.max_failures)
    total = len(read_jsonl(args.out))
    print(f"wrote {stats['written']} plans ({stats['subtasks']} subtasks, {stats['fallback']} fallbacks, "
          f"{stats['repaired']} repaired), {stats['failed']} failed; {total} plans in {args.out}")
    return 1 if stats["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
