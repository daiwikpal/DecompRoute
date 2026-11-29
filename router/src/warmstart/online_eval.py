"""Frozen vs adaptive online evaluation of the router on executed plans.

For each question in the split (seeded order, identical across modes):

  decisions = router.route_plan(plan)
  result    = execute_workflow(plan, {sid: tier}, escalation off,
                               supervisor reviewing every node,
                               query context "all", scorer answer format)
  correct   = score(scorer, gold, str(final_answer), query)
  updates   = rewards_from_workflow(decisions, workflow_result)   # router.feedback
  adaptive: router.update(decisions, rewards)  after each question
  frozen:   never update

Every line of --out carries the decisions (p/utility/x per subtask), the
supervisor feedback, the rewards actually applied and the full execution
records, so an adaptive run can be replayed to rebuild router state on resume
and so --summary can post-process either mode.

Usage (from router/, Ollama serving the tiers + supervisor):
  python -m warmstart.online_eval --mode frozen --out data/eval/frozen.jsonl
  python -m warmstart.online_eval --mode adaptive --alpha 0.3 --out data/eval/adaptive.jsonl \
      --checkpoint-dir data/eval/adaptive_router
  python -m warmstart.online_eval --summary data/eval/frozen.jsonl data/eval/adaptive.jsonl \
      [--swaps data/v2/swaps.jsonl]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_DIR.parent

IMPACT_LEVELS = ("low", "high", "very_high")
PARAMS_B = {"small": 4, "medium": 14, "large": 32, "reviewer": 12}


def escalation_policy(enabled: bool = False):
    from execution.escalation_policy import EscalationPolicy
    if enabled:
        # default caps/cross-check, but supervise every node as in off mode
        return EscalationPolicy(impact_overrides={
            lvl: {"review_every_success": True} for lvl in IMPACT_LEVELS})
    return EscalationPolicy(impact_overrides={
        lvl: {"max_escalations": 0, "cross_check": False, "review_every_success": True}
        for lvl in IMPACT_LEVELS})


def default_execute_workflow():
    from execution.workflow_executor import execute_workflow
    return execute_workflow


# ---------------------------------------------------------------- one question


def run_question(row: dict, router, execute_workflow, run_dir: Path,
                 escalation: bool = False, combiner: bool = False,
                 score_answer=None) -> dict:
    """Route + execute one plan; returns the jsonl record (no update here)."""
    from router.feedback import rewards_from_workflow
    plan = row["plan"]
    started = time.perf_counter()
    decisions = router.route_plan(plan)
    tiers = {sid: d.tier for sid, d in decisions.items()}
    result = execute_workflow(
        plan, tiers,
        output_dir=str(run_dir) if run_dir is not None else None,
        stop_on_review=False,
        escalation_policy=escalation_policy(escalation),
        supervisor=None,
        include_query_context="all",
        answer_format=row["scorer"],
        max_concurrent_nodes=1,
        enable_combiner=combiner,
    )
    route_execute_wall_s = time.perf_counter() - started
    if score_answer is None:
        from .scoring import score as score_answer
    final = result.get("final_answer")
    correct = score_answer(row["scorer"], row["answer"], None if final is None else str(final),
                           plan["query"])
    updates = rewards_from_workflow(decisions, result)
    skipped = {sid: "no_conclusive_review"
               for sid in decisions
               if not any(u["sid"] == sid for u in updates)}
    return {
        "qid": row["qid"],
        "source": row["source"],
        "scorer": row["scorer"],
        "combiner_enabled": combiner,
        "combiner_node_ids": [sid for sid, node in (result.get("node_results") or {}).items()
                              if node.get("execution_route") == "combiner"],
        "tiers": tiers,
        "decisions": {sid: {"p": d.p, "utility": d.utility, "x": d.x.tolist()}
                      for sid, d in decisions.items()},
        "final": None if final is None else str(final),
        "correct": None if correct is None else int(bool(correct)),
        "router_feedback": result.get("router_feedback"),
        "updates": updates,
        "skipped": skipped,
        "executions": result.get("executions") or [],
        "wall_clock_s": (result.get("accounting") or {}).get("workflow_wall_clock_s"),
        "route_execute_wall_s": route_execute_wall_s,
        "accounting_complete": (result.get("accounting") or {}).get("complete"),
        "status": result.get("status"),
    }


def replay_updates(router, records: list[dict]) -> int:
    """Re-apply saved per-arm update items in order -> rebuilt router state."""
    n = 0
    for rec in records:
        items = rec.get("updates") or []
        if not items:
            continue
        decisions = {
            sid: type("D", (), {"x": np.asarray(d["x"], dtype=np.float64),
                                "tier": rec["tiers"][sid]})()
            for sid, d in rec["decisions"].items()
        }
        router.update_arms(decisions, items)
        n += len(items)
    return n


# ---------------------------------------------------------------- driver


def ordered_rows(plans_path: Path, split: str, seed: int) -> list[dict]:
    from .decompose_pool import read_jsonl
    rows = read_jsonl(plans_path)
    if split != "all":
        rows = [r for r in rows if r["split"] == split]
    random.Random(seed).shuffle(rows)
    return rows


def eval_run(args, router=None, execute_workflow=None) -> int:
    from .decompose_pool import read_jsonl

    out_path: Path = args.out
    run_dir = out_path.parent / "runs"
    rows = ordered_rows(args.plans, args.split, args.seed)
    done_recs = read_jsonl(out_path)
    if any(r.get("combiner_enabled", False) != args.combiner for r in done_recs):
        raise ValueError("Cannot resume with a different combiner setting; use a new --out file.")
    done = {r["qid"] for r in done_recs}
    rows = [r for r in rows if r["qid"] not in done]
    if args.limit is not None:
        rows = rows[:args.limit]

    if router is None:
        from router import Router
        router = Router.load(bandit_dir=args.bandit_dir, features_dir=args.features_dir,
                             alpha=args.alpha, lam=args.lam)
    if args.mode == "adaptive" and done_recs:
        n = replay_updates(router, done_recs)
        print(f"replayed {n} updates from {len(done_recs)} done questions", flush=True)

    if execute_workflow is None:
        execute_workflow = default_execute_workflow()
    run_dir.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    t0 = time.perf_counter()
    with open(out_path, "a") as out:
        for i, row in enumerate(rows, 1):
            rec = run_question(row, router, execute_workflow, run_dir / row["qid"],
                               escalation=args.escalation == "on", combiner=args.combiner)
            rec["mode"], rec["alpha"], rec["escalation"] = args.mode, args.alpha, args.escalation
            if args.mode == "adaptive" and rec["updates"]:
                router.update_arms(
                    {sid: type("D", (), {"x": np.asarray(d["x"], dtype=np.float64),
                                         "tier": rec["tiers"][sid]})()
                     for sid, d in rec["decisions"].items()},
                    rec["updates"])
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            stats["n"] += 1
            stats["correct"] += rec["correct"] or 0
            if i % 10 == 0 or i == len(rows):
                rate = stats["n"] / (time.perf_counter() - t0)
                print(f"{i}/{len(rows)}  {rate * 60:.1f} q/min  "
                      f"acc={stats['correct'] / stats['n']:.3f}", flush=True)

    if args.checkpoint_dir:
        Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        router.bandit.save(Path(args.checkpoint_dir) / "linucb.npz")
        print(f"router checkpoint -> {args.checkpoint_dir}/linucb.npz "
              f"(baseline {args.bandit_dir} untouched)", flush=True)
    return 0


# ---------------------------------------------------------------- summary


def _execution_tokens(rec: dict) -> dict:
    task = {"prompt_tokens": 0, "completion_tokens": 0, "latency_s": 0.0}
    reviewer = dict(task)
    for e in rec.get("executions") or []:
        slot = reviewer if e.get("tier") == "reviewer" else task
        slot["prompt_tokens"] += e.get("prompt_tokens") or 0
        slot["completion_tokens"] += e.get("completion_tokens") or 0
        slot["latency_s"] += e.get("latency_s") or 0.0
    return {"task": task, "reviewer": reviewer}


def _weighted_cost(rec: dict) -> dict:
    """params_B x tokens (params already in billions), split task vs reviewer."""
    out = {"task": 0.0, "reviewer": 0.0}
    for e in rec.get("executions") or []:
        slot = "reviewer" if e.get("tier") == "reviewer" else "task"
        out[slot] += PARAMS_B.get(e.get("tier"), 0) * (
            (e.get("prompt_tokens") or 0) + (e.get("completion_tokens") or 0))
    return out


def _tier_blocks(records: list[dict], size: int = 50) -> list[dict]:
    blocks = []
    for i in range(0, len(records), size):
        mix = Counter(t for r in records[i:i + size] for t in r["tiers"].values())
        n = sum(mix.values()) or 1
        blocks.append({t: round(mix[t] / n, 3) for t in ("small", "medium", "large")})
    return blocks


def summarize(records: list[dict], swap_labels: dict | None = None) -> dict:
    n = len(records)
    correct = [r["correct"] for r in records if r["correct"] is not None]
    tokens = {"task": Counter(), "reviewer": Counter()}
    weighted = {"task": 0.0, "reviewer": 0.0}
    walls, lat_sum, comp_tokens = [], 0.0, 0
    agrees_final, n_final = 0, 0
    cm = Counter()  # supervisor vs swap label confusion: tp/fp/tn/fn
    cm_src = Counter()  # (source, cell) split
    src_counts = Counter()  # update items by source
    good = bad = n_agree = 0  # router calls on label-disagreeing subtasks

    for r in records:
        tk = _execution_tokens(r)
        for part in ("task", "reviewer"):
            tokens[part].update(tk[part])
        comp_tokens += tk["task"]["completion_tokens"] + tk["reviewer"]["completion_tokens"]
        lat_sum += tk["task"]["latency_s"] + tk["reviewer"]["latency_s"]
        if r.get("wall_clock_s") is not None:
            walls.append(r["wall_clock_s"])
        w = _weighted_cost(r)
        weighted["task"] += w["task"]
        weighted["reviewer"] += w["reviewer"]

        for item in r.get("updates") or []:
            src = item.get("source", "?")
            src_counts[src] += 1
            pred = bool(item.get("reward", 0) >= 0.5)
            agrees_final += int(pred == bool(r["correct"]))
            n_final += 1
            if swap_labels is not None:
                lab = swap_labels.get((r["qid"], item["sid"], item["tier"]))
                if lab is not None:
                    cell = ("t" if pred == bool(lab) else "f") + ("p" if pred else "n")
                    cm[cell] += 1
                    cm_src[(src, cell)] += 1

        if swap_labels is not None:
            for sid, tier in r["tiers"].items():
                labs = {t: swap_labels.get((r["qid"], sid, t))
                        for t in ("small", "medium", "large")}
                if any(v is None for v in labs.values()):
                    continue
                if len(set(labs.values())) == 1:
                    n_agree += 1
                elif labs[tier]:
                    good += 1
                else:
                    bad += 1

    def _per_q(v: float) -> float:
        return round(v / n, 1) if n else 0.0

    out = {
        "n": n,
        "accuracy": round(sum(correct) / len(correct), 4) if correct else None,
        "tokens_total": {p: {k: int(v) for k, v in tokens[p].items()} for p in tokens},
        "tokens_per_q": {
            p: {"input": _per_q(tokens[p]["prompt_tokens"]),
                "output": _per_q(tokens[p]["completion_tokens"]),
                "total": _per_q(tokens[p]["prompt_tokens"] + tokens[p]["completion_tokens"])}
            for p in tokens},
        "params_x_tokens_k_per_q": {p: _per_q(weighted[p] / 1000) for p in weighted},
        "wall_mean_s": round(sum(walls) / len(walls), 2) if walls else None,
        "wall_p50_s": round(float(np.median(walls)), 2) if walls else None,
        "wall_p95_s": round(float(np.percentile(walls, 95)), 2) if walls else None,
        "throughput_tok_per_s": round(comp_tokens / lat_sum, 1) if lat_sum else None,
        "tier_mix_per_50": _tier_blocks(records),
        "supervisor": {
            "agree_with_final_correctness": round(agrees_final / n_final, 4) if n_final else None,
            "n_final": n_final,
        },
    }
    out["updates_by_source"] = dict(src_counts)
    if swap_labels is not None:
        n_label = sum(cm.values())
        out["supervisor"]["confusion_vs_swap_label"] = {
            "tp": cm["tp"], "fp": cm["fp"], "tn": cm["tn"], "fn": cm["fn"]}
        out["supervisor"]["agree_with_swap_label"] = round(
            (cm["tp"] + cm["tn"]) / n_label, 4) if n_label else None
        out["supervisor"]["n_label"] = n_label
        out["router_calls"] = {"good": good, "bad": bad, "n_agree": n_agree}
        out["supervisor"]["confusion_by_source"] = {
            src: {"tp": cm_src[(src, "tp")], "fp": cm_src[(src, "fp")],
                  "tn": cm_src[(src, "tn")], "fn": cm_src[(src, "fn")]}
            for src in src_counts}
    return out


def load_swap_labels(swaps_path: Path) -> dict:
    from .decompose_pool import read_jsonl
    labels = {}
    for rec in read_jsonl(swaps_path):
        for sid, by_tier in (rec.get("labels") or {}).items():
            for tier, q in by_tier.items():
                labels[(rec["qid"], sid, tier)] = q
    return labels


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", nargs="+", type=Path, metavar="EVAL_JSONL",
                    help="no model calls: summarize one or two eval files and exit")
    ap.add_argument("--swaps", type=Path, help="v2 swaps.jsonl for supervisor-vs-label agreement")
    ap.add_argument("--plans", type=Path, default=Path("data/v2/plans.jsonl"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--bandit-dir", type=Path, default=PROJECT_DIR / "data/bandit")
    ap.add_argument("--features-dir", type=Path, default=PROJECT_DIR / "data/features")
    ap.add_argument("--mode", choices=["frozen", "adaptive"], default="frozen")
    ap.add_argument("--escalation", choices=["off", "on"], default="off")
    ap.add_argument("--combiner", action="store_true",
                    help="use the existing combiner for multi-parent synthesis nodes")
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--lam", type=float, default=None,
                    help="cost weight override (default: read from results.json)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, default=Path("data/eval/online.jsonl"))
    ap.add_argument("--checkpoint-dir", type=Path)
    args = ap.parse_args(argv)

    if args.summary:
        swap_labels = load_swap_labels(args.swaps) if args.swaps else None
        for path in args.summary:
            from .decompose_pool import read_jsonl
            summary = summarize(read_jsonl(path), swap_labels)
            summary["file"] = str(path)
            print(json.dumps(summary, indent=1))
            path.with_suffix(path.suffix + ".summary.json").write_text(
                json.dumps(summary, indent=1) + "\n")
        return 0

    return eval_run(args)


if __name__ == "__main__":
    sys.exit(main())
