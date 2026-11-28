"""v2 ablation table from swap-run records (test split by default).

Rows: direct small/medium/large, decomposed full small/medium/large
(reference is full-large), and the fitted router as an offline estimate
(chosen-tier accuracy from the bandit's predicted p on the terminal node;
per-subtask cost from each sid's node_call on its chosen tier).

Columns: accuracy; input/output/total tokens per question (planner tokens
from plans.jsonl added to decomposed rows, counted at 14 B params);
params*B x tokens in thousands per question; critical-path latency
mean/P50/P95; throughput (output tokens / summed call latency).

Usage (from router/):
  python -m warmstart.v2_ablation \
      --swaps data/v2/swaps.jsonl --plans data/v2/plans.jsonl \
      --features-dir data/v2/features_allnode --bandit-dir data/v2/bandit_allnode \
      --split test --out-json data/v2/ablation.json --out-csv data/v2/ablation.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PLANNER_PARAMS_B = 14.0
TIERS = ("small", "medium", "large")
TIER_PARAMS_B = {"small": 4.0, "medium": 14.0, "large": 32.0}


def params_b(call: dict) -> float:
    return TIER_PARAMS_B.get(call.get("tier"), 0.0)


def iter_jsonl(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _tok(call):
    return float(call.get("prompt_tokens") or 0), float(call.get("completion_tokens") or 0)




def _pct(vals, p):
    return float(np.percentile(np.asarray(vals, dtype=float), p)) if len(vals) else 0.0


def _crit_path(plan, lat_by_sid: dict[str, float]) -> float:
    by_id = {s["id"]: s for s in plan["subtasks"]}
    memo: dict[str, float] = {}

    def path(sid: str, seen=frozenset()) -> float:
        if sid in memo:
            return memo[sid]
        node = by_id.get(sid) or {}
        deps = [d for d in node.get("depends_on", []) if d in by_id and d not in seen]
        memo[sid] = float(lat_by_sid.get(sid, 0.0)) + max(
            (path(d, seen | {sid}) for d in deps), default=0.0)
        return memo[sid]

    return max((path(s["id"]) for s in plan["subtasks"]), default=0.0)


class _Row:
    def __init__(self):
        self.n = self.correct = 0
        self.tok_in = self.tok_out = 0.0
        self.pxt = 0.0
        self.lat_sum = 0.0
        self.crits: list[float] = []

    def add(self, correct, tok_in, tok_out, params_x_tok, lat_sum, crit):
        self.n += 1
        self.correct += int(bool(correct))
        self.tok_in += tok_in
        self.tok_out += tok_out
        self.pxt += params_x_tok
        self.lat_sum += lat_sum
        self.crits.append(crit)

    def as_dict(self):
        n = max(self.n, 1)
        return {
            "n": self.n,
            "accuracy": round(self.correct / n, 4),
            "tokens_per_q": {"input": round(self.tok_in / n, 1),
                             "output": round(self.tok_out / n, 1),
                             "total": round((self.tok_in + self.tok_out) / n, 1)},
            "params_x_tokens_k_per_q": round(self.pxt / n / 1000.0, 1),
            "critical_path_s": {"mean": round(float(np.mean(self.crits)), 2),
                                "p50": round(_pct(self.crits, 50), 2),
                                "p95": round(_pct(self.crits, 95), 2)},
            "throughput_tok_per_s": round(self.tok_out / self.lat_sum, 2) if self.lat_sum else 0.0,
        }


def _planner_tok(plan_rec):
    return (float(plan_rec.get("prompt_tokens") or 0),
            float(plan_rec.get("completion_tokens") or 0))


def _run_stats(run: dict, planner_tok) -> tuple:
    """(correct, tok_in, tok_out, params_x_tok, lat_sum, crit)."""
    calls = run.get("calls", {})
    vals = calls.values() if isinstance(calls, dict) else calls
    ti = to = pxt = lat = 0.0
    for c in vals:
        i, o = _tok(c)
        ti += i
        to += o
        pxt += params_b(c) * (i + o)
        lat += float(c.get("latency_s") or 0)
    pi, po = planner_tok
    ti += pi
    to += po
    pxt += PLANNER_PARAMS_B * (pi + po)
    return (run.get("q"), ti, to, pxt, lat,
            float(run.get("critical_path_s") or 0.0))


def _direct_stats(run: dict) -> tuple:
    c = run["call"]
    i, o = _tok(c)
    pxt = params_b(c) * (i + o)
    lat = float(c.get("latency_s") or 0)
    return (run.get("q"), i, o, pxt, lat, float(run.get("critical_path_s") or lat))


def _router_stats(rec, decisions, planner_tok):
    """Offline estimate: chosen-tier node_call per subtask."""
    ti = to = pxt = lat = 0.0
    lats: dict[str, float] = {}
    for sid, d in decisions.items():
        tier = d.tier
        swap = rec["swaps"].get(tier, {}).get(sid)
        node_call = (swap or {}).get("node_call")
        if node_call is None:
            # fallback/unsampled sid: reuse the reference call's shape at that tier
            ref = rec["reference"]["calls"].get(sid) or {}
            node_call = {**ref, "tier": tier}
        i, o = _tok(node_call)
        ti += i
        to += o
        pxt += TIER_PARAMS_B[tier] * (i + o)
        l = float(node_call.get("latency_s") or 0)
        lat += l
        lats[sid] = l
    pi, po = planner_tok
    ti += pi
    to += po
    pxt += PLANNER_PARAMS_B * (pi + po)
    crit = _crit_path(rec["plan"], lats) if "plan" in rec else sum(lats.values())
    return ti, to, pxt, lat, crit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--swaps", type=Path, required=True)
    ap.add_argument("--plans", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--features-dir", type=Path, default=None)
    ap.add_argument("--bandit-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    args = ap.parse_args(argv)

    planner_tok = {r["qid"]: _planner_tok(r) for r in iter_jsonl(args.plans)}
    plans = {r["qid"]: r["plan"] for r in iter_jsonl(args.plans)}

    router = None
    if args.bandit_dir:
        from router import Router
        router = Router.load(bandit_dir=args.bandit_dir, features_dir=args.features_dir)

    rows = {f"direct_{t}": _Row() for t in TIERS}
    rows.update({f"full_{t}": _Row() for t in TIERS})
    if router:
        rows["router"] = _Row()

    n = 0
    for rec in iter_jsonl(args.swaps):
        if rec.get("split") != args.split:
            continue
        n += 1
        pt = planner_tok.get(rec["qid"], (0.0, 0.0))
        for t in TIERS:
            if t in rec.get("direct", {}):
                rows[f"direct_{t}"].add(*_direct_stats(rec["direct"][t]))
            run = rec["reference"] if t == "large" else rec.get("full", {}).get(t)
            if run:
                rows[f"full_{t}"].add(*_run_stats(run, pt))
        if router:
            decisions = router.route_plan(plans[rec["qid"]])
            ti, to, pxt, lat, crit = _router_stats(
                {**rec, "plan": plans[rec["qid"]]}, decisions, pt)
            # accuracy estimate: predicted p of the terminal node's chosen tier
            d = decisions[plans[rec["qid"]]["terminal_id"]]
            rows["router"].add(d.p[d.tier], ti, to, pxt, lat, crit)

    out = {name: row.as_dict() for name, row in rows.items()}
    out["_meta"] = {"swaps": str(args.swaps), "plans": str(args.plans),
                    "split": args.split, "n_questions": n,
                    "planner_params_b": PLANNER_PARAMS_B,
                    "note": "router row is an offline estimate "
                            "(terminal predicted p; chosen-tier node_call cost)"}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2))
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "n", "accuracy", "tok_in_per_q", "tok_out_per_q",
                    "tok_total_per_q", "params_x_tokens_k_per_q",
                    "crit_mean_s", "crit_p50_s", "crit_p95_s", "throughput_tok_per_s"])
        for name, d in out.items():
            if name.startswith("_"):
                continue
            w.writerow([name, d["n"], d["accuracy"], d["tokens_per_q"]["input"],
                        d["tokens_per_q"]["output"], d["tokens_per_q"]["total"],
                        d["params_x_tokens_k_per_q"], d["critical_path_s"]["mean"],
                        d["critical_path_s"]["p50"], d["critical_path_s"]["p95"],
                        d["throughput_tok_per_s"]])
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
