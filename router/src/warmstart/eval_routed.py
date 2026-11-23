"""Real end-to-end eval of the router: execute whole plans with routed tiers.

Unlike the swap-run estimate (one subtask swapped, everything else on large),
every subtask here runs on the tier its policy picks, and downstream subtasks
consume those outputs. Policies:

  router          Router.load() defaults (val-picked lam, no forcing)
  router_forced   same, terminal and first (no depends_on) subtasks pinned to large
  all_small / all_medium / all_large   every subtask on one tier

Two stages:
  1. --assign (CPU, no models): route every selected plan, write
     data/eval/assignments.json {policy: {qid: {sid: tier}}}.
  2. run (GPU, Ollama serving the tiers): execute each plan once per policy,
     score the final answer, append one line per qid to data/eval/routed.jsonl:
     {"qid", "source", "split", "scorer", "answer",
      "policies": {policy: {"assign", "final", "q", "parsed", "calls": {sid: Call}}}}
Resumable: finished qids are skipped. --seed-cache copies the swap-run SQLite
caches into --cache first; keys hash (model, messages, settings), so a hit is
exactly the response the model would give again at temperature 0.

Usage (from router/):
  python -m warmstart.eval_routed --assign --splits test
  python -m warmstart.eval_routed --splits test --seed-cache data/swaps/shard*.sqlite
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .decompose_pool import file_sha256, git_commit, read_jsonl
from .executor import TIERS, CallCache, GenSettings, OllamaChat, execute_plan
from .scoring import score
from .swap_runs import parse_endpoints, run_settings

FIXED = {f"all_{t}": t for t in TIERS}
POLICIES = ("router", "router_forced", *FIXED)


def make_assignments(plans: list[dict]) -> dict:
    from router import Router

    routers = {"router": Router.load(), "router_forced": Router.load(force_large=("terminal", "first"))}
    out = {p: {} for p in POLICIES}
    for row in plans:
        for name, r in routers.items():
            out[name][row["qid"]] = r(row)
        for name, t in FIXED.items():
            out[name][row["qid"]] = {s["id"]: t for s in row["plan"]["subtasks"]}
    out["_meta"] = {"lam": routers["router"].lam, "git_commit": git_commit()}
    return out


def seed_cache(cache: Path, sources: list[Path]) -> int:
    CallCache(cache)  # create table
    db = sqlite3.connect(str(cache))
    before = db.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
    for src in sources:
        db.execute("ATTACH DATABASE ? AS src", (f"file:{src}?mode=ro",))
        db.execute("INSERT OR IGNORE INTO calls SELECT key, value FROM src.calls")
        db.commit()
        db.execute("DETACH DATABASE src")
    n = db.execute("SELECT COUNT(*) FROM calls").fetchone()[0] - before
    db.close()
    return n


def run_query(row: dict, chat, assignments: dict) -> dict:
    plan = row["plan"]
    rec = {k: row[k] for k in ("qid", "source", "split", "scorer", "answer")}
    rec["policies"] = {}
    for name in POLICIES:
        assign = assignments[name][row["qid"]]
        calls = execute_plan(plan, chat, assign, row["scorer"])
        rec["policies"][name] = {"assign": assign, "final": calls[plan["terminal_id"]].answer,
                                 "calls": {sid: c.to_dict() for sid, c in calls.items()}}
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plans", type=Path, default=Path("data/plans.jsonl"))
    ap.add_argument("--assignments", type=Path, default=Path("data/eval/assignments.json"))
    ap.add_argument("--out", type=Path, default=Path("data/eval/routed.jsonl"))
    ap.add_argument("--cache", type=Path, default=Path("data/eval/cache.sqlite"))
    ap.add_argument("--seed-cache", nargs="*", type=Path, default=[])
    ap.add_argument("--splits", default="test")
    ap.add_argument("--assign", action="store_true", help="only write the assignments (CPU)")
    ap.add_argument("--endpoints")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args(argv)

    splits = set(args.splits.split(","))
    plans = [p for p in read_jsonl(args.plans) if p["split"] in splits]
    if args.assign:
        args.assignments.parent.mkdir(parents=True, exist_ok=True)
        a = make_assignments(plans)
        args.assignments.write_text(json.dumps(a, indent=1) + "\n")
        print(f"wrote assignments for {len(plans)} plans to {args.assignments} (lam={a['_meta']['lam']:.4f})")
        return 0

    assignments = json.loads(args.assignments.read_text())
    missing = [p["qid"] for p in plans if p["qid"] not in assignments["router"]]
    if missing:
        raise SystemExit(f"{len(missing)} plans have no assignment; re-run --assign")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.seed_cache:
        print(f"seeded {seed_cache(args.cache, args.seed_cache)} cached calls", flush=True)
    done = {r["qid"] for r in read_jsonl(args.out)}
    rows = [p for p in plans if p["qid"] not in done]
    gen = GenSettings()
    endpoints = parse_endpoints(args.endpoints, list(TIERS))
    chat = OllamaChat(endpoints, gen=gen, cache=CallCache(args.cache), timeout_s=args.timeout)
    args.out.with_name(args.out.name + ".meta.json").write_text(json.dumps({
        "settings": run_settings("large", [], list(TIERS), gen), "model_digests": chat.model_digests(),
        "plans_sha256": file_sha256(args.plans), "assignments_sha256": file_sha256(args.assignments),
        "lam": assignments["_meta"]["lam"], "git_commit": git_commit()}, indent=1) + "\n")
    print(f"{len(done)} done, {len(rows)} to go; endpoints {endpoints}", flush=True)

    failed, written, start = 0, 0, time.perf_counter()
    acc = {p: 0 for p in POLICIES}
    with open(args.out, "a") as out, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_query, r, chat, assignments): r for r in rows}
        for fut in as_completed(futures):
            row = futures[fut]
            try:
                rec = fut.result()
            except Exception as e:
                print(f"[failed] {row['qid']}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                failed += 1
                continue
            for name, pol in rec["policies"].items():  # scoring on the main thread (math-verify)
                result = score(rec["scorer"], rec["answer"], pol["final"], row["plan"]["query"])
                pol["q"], pol["parsed"] = int(bool(result)), result is not None
                acc[name] += pol["q"]
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            written += 1
            if written % 10 == 0 or written + failed == len(rows):
                rate = (written + failed) / (time.perf_counter() - start)
                print(f"{written + failed}/{len(rows)} {rate * 60:.1f} q/min  "
                      + " ".join(f"{p}={acc[p] / written:.3f}" for p in POLICIES), flush=True)
    print(f"wrote {written}, failed {failed}; {len(read_jsonl(args.out))} in {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
