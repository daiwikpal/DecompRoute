"""Export aligned held-out ablation and live evaluation tables for the notebook."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np

TIERS = ("small", "medium", "large")
POLICIES = {"frozen_v1": "frozen", "frozen_v2": "frozen", "adaptive_v2": "adaptive"}
MODELS_B = {
    "qwen2.5:14b": 14,
    "qwen3:4b-q4_K_M": 4,
    "qwen3:14b-q4_K_M": 14,
    "qwen3:32b-q4_K_M": 32,
    "qwen3:4b-instruct": 4,
    "gemma4:12b": 12,
}
ROLES = ("planner", *TIERS, "reviewer", "combiner")


def read_rows(path: Path) -> dict:
    rows = {}
    with path.open() as file:
        for line in file:
            r = json.loads(line)
            if r["qid"] in rows:
                raise ValueError(f"Duplicate {r['qid']} in {path}")
            rows[r["qid"]] = r
    return rows


def question_metrics(policy, plan, correct, calls, *, decomposed, latency_s, latency_kind):
    calls = list(calls)
    if decomposed:
        calls.extend({**c, "tier": "planner"} for c in plan["calls"])
    row = {
        "policy": policy, "qid": plan["qid"], "dataset": plan["source"],
        "correct": int(correct == 1), "scored": int(correct is not None),
        "latency_s": latency_s, "latency_kind": latency_kind,
        "call_latency_s": 0.0, "missing_usage_calls": 0,
    }
    for role in ROLES:
        for key in ("input_tokens", "output_tokens", "cost_k", "calls"):
            row[f"{role}_{key}"] = 0
    for call in calls:
        if call.get("status") == "skipped":
            continue
        role, model = call["tier"], call["model"]
        if role not in ROLES or model not in MODELS_B:
            raise ValueError(f"Unrecognized execution role or model: {role}, {model}")
        ti, to = call.get("prompt_tokens"), call.get("completion_tokens")
        row["missing_usage_calls"] += int(ti is None or to is None)
        row[f"{role}_input_tokens"] += ti or 0
        row[f"{role}_output_tokens"] += to or 0
        row[f"{role}_cost_k"] += MODELS_B[model] * ((ti or 0) + (to or 0)) / 1000
        row[f"{role}_calls"] += 1
        row["call_latency_s"] += call.get("latency_s") or 0
    for key in ("input_tokens", "output_tokens", "cost_k"):
        row[key] = sum(row[f"{role}_{key}"] for role in ROLES)
    row["total_tokens"] = row["input_tokens"] + row["output_tokens"]
    return row


def ablation_rows(plans, swaps):
    for qid, plan in plans.items():
        record = swaps[qid]
        if record["backend"] != "real" or record["source"] != plan["source"]:
            raise ValueError(f"Unexpected swap provenance for {qid}")
        for tier in TIERS:
            direct = record["direct"][tier]
            full = record["reference"] if tier == "large" else record["full"][tier]
            yield question_metrics(
                f"direct_{tier}", plan, direct["q"], [direct["call"]], decomposed=False,
                latency_s=direct["call"]["latency_s"], latency_kind="direct model call",
            )
            yield question_metrics(
                f"full_{tier}", plan, full["q"], full["calls"].values(), decomposed=True,
                latency_s=plan["latency_s"] + full["critical_path_s"],
                latency_kind="planner + executor critical-path estimate",
            )


def live_rows(policy, plans, runs, swaps=None):
    rows = []
    for position, (qid, r) in enumerate(runs.items(), 1):
        plan = plans[qid]
        if (r["source"] != plan["source"] or r["mode"] != POLICIES[policy]
                or r["alpha"] != 0 or r["escalation"] != "off" or not r["combiner_enabled"]):
            raise ValueError(f"Unexpected live evaluation settings for {policy}: {qid}")
        row = question_metrics(
            policy, plan, r["correct"], r["executions"], decomposed=True,
            latency_s=plan["latency_s"] + r["route_execute_wall_s"],
            latency_kind="saved planner + measured route/execute wall time",
        )
        combo = set(r["combiner_node_ids"])
        tiers = Counter(t for sid, t in r["tiers"].items() if sid not in combo)
        row.update({
            "position": position, "workflow_status": r["status"],
            "accounting_complete": r["accounting_complete"],
            "combiner_nodes": len(combo), "eligible_feedback": len(r["updates"]),
            "applied_updates": len(r["updates"]) if r["mode"] == "adaptive" else 0,
            **{f"assigned_{tier}": tiers[tier] for tier in TIERS},
        })
        if swaps is not None:
            labels = swaps[qid]["labels"]
            calls = Counter(good=0, bad=0, agree=0)
            verdicts = Counter(tp=0, fp=0, tn=0, fn=0)
            for sid, tier in r["tiers"].items():
                by_tier = labels.get(sid, {})
                if sid in combo or any(by_tier.get(t) not in (0, 1) for t in TIERS):
                    continue
                calls["agree" if len({by_tier[t] for t in TIERS}) == 1
                      else "good" if by_tier[tier] else "bad"] += 1
            for update in r["updates"]:
                label = labels.get(update["sid"], {}).get(update["tier"])
                if label in (0, 1):
                    predicted = update["reward"] == 1
                    verdicts[("t" if predicted == bool(label) else "f")
                             + ("p" if predicted else "n")] += 1
            row.update({f"swap_{k}": v for k, v in calls.items()})
            row.update({f"supervisor_swap_{k}": v for k, v in verdicts.items()})
        rows.append(row)
    return rows


def aggregate(rows, dataset):
    n = len(rows)
    lat = [r["latency_s"] for r in rows if r["latency_s"] is not None]
    wall = sum(r["call_latency_s"] for r in rows)
    keys = ("input_tokens", "output_tokens", "total_tokens", "cost_k",
            *(f"{role}_cost_k" for role in ROLES))
    return {
        "policy": rows[0]["policy"], "dataset": dataset, "n": n,
        "correct": sum(r["correct"] for r in rows),
        "unscored": n - sum(r["scored"] for r in rows),
        "accuracy": mean(r["correct"] for r in rows),
        **{f"{key}_per_q": mean(r[key] for r in rows) for key in keys},
        "latency_kind": rows[0]["latency_kind"], "latency_n": len(lat),
        "latency_mean_s": mean(lat) if lat else None,
        "latency_p50_s": float(np.percentile(lat, 50)) if lat else None,
        "latency_p95_s": float(np.percentile(lat, 95)) if lat else None,
        "output_tokens_per_call_second": sum(r["output_tokens"] for r in rows) / wall if wall else None,
        "combiner_calls": sum(r["combiner_calls"] for r in rows),
        "missing_usage_calls": sum(r["missing_usage_calls"] for r in rows),
        "incomplete_workflows": sum(r.get("accounting_complete") is False for r in rows),
    }


def paired(left, right, dataset):
    wins = sum(b["correct"] > a["correct"] for a, b in zip(left, right, strict=True))
    losses = sum(b["correct"] < a["correct"] for a, b in zip(left, right, strict=True))
    discordant = wins + losses
    return {
        "baseline": left[0]["policy"], "candidate": right[0]["policy"], "dataset": dataset,
        "n": len(left), "wins": wins, "losses": losses, "ties": len(left) - discordant,
        "accuracy_delta_pp": 100 * (wins - losses) / len(left),
        "exact_mcnemar_p": min(1.0, 2 * sum(comb(discordant, k) for k in range(min(wins, losses) + 1))
                               / 2**discordant),
        "cost_delta_k_per_q": mean(b["cost_k"] - a["cost_k"] for a, b in zip(left, right, strict=True)),
    }


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def feature_rows(data):
    for variant in ("base", "allnode"):
        results = json.loads((data / f"bandit_{variant}" / "results.json").read_text())
        for point, values in results["operating_points"]["full"].items():
            yield {
                "features": variant, "validation_operating_point": point, "lambda": values["lam"],
                "test_swap_accuracy": values["test"]["accuracy"],
                "test_normalized_subtask_cost": values["test"]["cost"],
            }


def export(data: Path, output: Path, ablations_only: bool):
    plans = {qid: r for qid, r in read_rows(data / "plans.jsonl").items() if r["split"] == "test"}
    swaps = {qid: r for qid, r in read_rows(data / "swaps.jsonl").items() if r["split"] == "test"}
    if len(plans) != 250 or plans.keys() != swaps.keys():
        raise ValueError("Expected exactly the same 250 test questions in plans and swaps")
    rows = list(ablation_rows(plans, swaps))
    live = {}
    order = None
    if not ablations_only:
        for policy in POLICIES:
            runs = read_rows(data / "eval" / f"{policy}.jsonl")
            if plans.keys() != runs.keys() or (order is not None and order != list(runs)):
                raise ValueError(f"Missing, extra, or out-of-order questions in {policy}")
            order = list(runs)
            live[policy] = live_rows(policy, plans, runs, swaps)
            rows.extend(live[policy])

    summary, comparisons = [], []
    for dataset in ("all", *sorted({r["source"] for r in plans.values()})):
        select = lambda run: [r for r in run if dataset == "all" or r["dataset"] == dataset]
        for policy in dict.fromkeys(r["policy"] for r in rows):
            summary.append(aggregate(select([r for r in rows if r["policy"] == policy]), dataset))
        if live:
            for left, right in (("frozen_v1", "frozen_v2"), ("frozen_v2", "adaptive_v2")):
                comparisons.append(paired(select(live[left]), select(live[right]), dataset))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "per_question.csv", rows)
    write_csv(output / "feature_ablation.csv", list(feature_rows(data)))
    if comparisons:
        write_csv(output / "paired.csv", comparisons)
    (output / "metadata.json").write_text(json.dumps({
        "complete": bool(live), "test_questions": len(plans),
        "questions_by_dataset": dict(Counter(r["source"] for r in plans.values())),
        "parameter_billions_by_model": MODELS_B, "split": "test",
        "seed": 0, "alpha": 0, "supervisor_in_live_policies": True,
        "combiner_in_live_policies": True, "escalation": "off",
        "cost_unit": "thousands of (billions of parameters x tokens) per question",
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ablations-only", action="store_true")
    args = parser.parse_args()
    export(args.data, args.out, args.ablations_only)


if __name__ == "__main__":
    main()
