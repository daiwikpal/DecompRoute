"""Write a stratified subsample of the pool: N rows per (split, source).

Used to build the v2 pool (seed 42): fit 320 mmlu_pro + 160 each of
math/gsm8k/hotpotqa (800), val 60/30/30/30 (150), test 100/50/50/50 (250).
Rows are kept unchanged; selection within each cell is a seeded shuffle.

Usage (from router/):
    python -m warmstart.subsample_pool --out data/v2/pool.jsonl
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from .decompose_pool import read_jsonl

# (split, source) -> take; sources not listed for a split are skipped.
V2_QUOTA = {
    "fit": {"mmlu_pro": 320, "math": 160, "gsm8k": 160, "hotpotqa": 160},
    "val": {"mmlu_pro": 60, "math": 30, "gsm8k": 30, "hotpotqa": 30},
    "test": {"mmlu_pro": 100, "math": 50, "gsm8k": 50, "hotpotqa": 50},
}


def subsample(rows: list[dict], quota: dict[str, dict[str, int]], seed: int) -> list[dict]:
    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        cells[(r["split"], r["source"])].append(r)
    rng = random.Random(seed)
    picked = set()
    for split, by_source in quota.items():
        for source, n in by_source.items():
            cell = cells.get((split, source), [])
            if len(cell) < n:
                raise SystemExit(f"pool has only {len(cell)} rows for ({split}, {source}); need {n}")
            picked.update(r["qid"] for r in rng.sample(cell, n))
    return [r for r in rows if r["qid"] in picked]  # keep pool order


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, default=Path("data/pool.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/v2/pool.jsonl"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    rows = subsample(read_jsonl(args.pool), V2_QUOTA, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(__import__("json").dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
