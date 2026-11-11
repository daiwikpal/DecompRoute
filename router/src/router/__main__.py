"""Routing-only CLI (no model calls):
  python -m router --qid gsm8k-01380 [--qid ...] [--lam 0.15] [--force terminal,first] [--json]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .routing import DEFAULT_BANDIT_DIR, DEFAULT_FEATURES_DIR, PROJECT_DIR, Router
from .tiers import TIERS


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plans", type=Path, default=PROJECT_DIR / "data" / "plans.jsonl")
    ap.add_argument("--bandit-dir", type=Path, default=DEFAULT_BANDIT_DIR)
    ap.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    ap.add_argument("--qid", action="append", required=True)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--force", default="", help="comma-separated: terminal,first")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    force = [s for s in args.force.split(",") if s]
    router = Router.load(args.bandit_dir, args.features_dir, lam=args.lam,
                         force_large=force, alpha=args.alpha)
    plans = {r["qid"]: r for r in read_jsonl(args.plans)}
    for qid in args.qid:
        rec = plans.get(qid)
        if rec is None:
            print(f"{qid}: not in {args.plans}")
            continue
        t0 = time.time()
        decisions = router.route_plan(rec)
        dt = time.time() - t0
        if args.json:
            print(json.dumps({"qid": qid, "lam": router.lam, "route_s": round(dt, 3),
                              "decisions": {s: d.to_dict() for s, d in decisions.items()}},
                             indent=2))
            continue
        by_id = {s["id"]: s for s in rec["plan"]["subtasks"]}
        print(f"{qid}  lam={router.lam}  force={router.force_large or '-'}  routed in {dt*1e3:.0f} ms")
        for sid, d in decisions.items():
            st = by_id[sid]
            deps = ",".join(st["depends_on"]) or "-"
            text = st["description"].replace("\n", " ")[:60]
            print(f"  {sid:4s} deps={deps:8s} {text}")
            print(f"       P(ok)   " + "  ".join(f"{t}:{d.p[t]:+.3f}" for t in TIERS) +
                  f"   -> {d.tier} ({d.model})" + (" [forced]" if d.forced else ""))
            print(f"       utility " + "  ".join(f"{t}:{d.utility[t]:+.3f}" for t in TIERS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
