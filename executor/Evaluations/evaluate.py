"""Compute DecompRoute evaluation metrics from benchmark run folders."""
import argparse, ast, csv, json, math, re, statistics
from collections import Counter, defaultdict
from pathlib import Path

from run_benchmark import score, last_number, _extract_code, AG_LABELS, norm

SUCCESS = {"succeeded", "success", "completed", "done"}
NOT_ATTEMPTED = {"", "pending", "skipped", "not_run", "blocked", "none"}
LABELS = {"sst2": ["positive", "negative"], "ag_news": AG_LABELS}

FIELDS = {
    "node_list": ("nodes", "node_results", "subtasks", "results"),
    "id": ("id", "node_id", "subtask_id"),
    "status": ("status", "state"),
    "attempts": ("attempts", "n_attempts", "attempt_count"),
    "retries": ("retries", "retry_count", "n_retries"),
    "escalated": ("escalated", "was_escalated", "escalation"),
    "inputs": ("inputs", "parent_outputs", "dependency_outputs", "received_inputs"),
    "output": ("output", "result", "answer", "final_output"),
    "history": ("attempt_history", "history", "attempt_log"),
    "tier": ("tier", "model", "executor_model"),
}


def pick(d, key, default=None):
    if isinstance(d, dict):
        for k in FIELDS[key]:
            if k in d:
                return d[k]
    return default


def pct(n, d):
    return round(100 * n / d, 1) if d else None


def quantile(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return round(xs[max(0, math.ceil(p / 100 * len(xs)) - 1)], 2)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 2) if xs else None


def latest_rows(path):
    latest = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            latest[r["id"]] = r
    return list(latest.values())


def read_jsonl(path):
    if not path or not Path(path).exists():
        return []
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def as_nodes(obj):
    if not isinstance(obj, dict):
        return None
    for k in FIELDS["node_list"]:
        v = obj.get(k)
        if isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values()):
            return [{**x, "_id": str(pick(x, "id", key))} for key, x in v.items()]
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            return [{**x, "_id": str(pick(x, "id"))} for x in v]
    return None


def load_nodes(row, run_dir):
    nodes = as_nodes(row.get("summary"))
    if nodes and any(pick(n, "status") is not None for n in nodes):
        return nodes, "summary"
    rid = row.get("run_id")
    if rid:
        for p in (run_dir / "workflows").rglob("*.json"):
            if str(rid) in str(p):
                try:
                    nodes = as_nodes(json.loads(p.read_text()))
                except (ValueError, OSError):
                    continue
                if nodes and any(pick(n, "status") is not None for n in nodes):
                    return nodes, str(p)
    return [], None


def load_deps(row):
    try:
        d = json.loads(Path(row["plan_path"]).read_text())
    except (KeyError, TypeError, ValueError, OSError):
        return {}
    plan = d.get("plan", d)
    return {str(s.get("id")): [str(x) for x in (s.get("depends_on") or [])]
            for s in plan.get("subtasks", [])}


def _esc_attempts(n):
    e = n.get("escalation") if isinstance(n, dict) else None
    if isinstance(e, dict) and isinstance(e.get("attempts"), list):
        return [a for a in e["attempts"] if isinstance(a, dict)]
    return None


def n_attempts(n):
    e = n.get("escalation") if isinstance(n, dict) else None
    if isinstance(e, dict):
        if isinstance(e.get("attempt_count"), int):
            return e["attempt_count"]
        a = _esc_attempts(n)
        if a:
            return len(a)
    a = pick(n, "attempts")
    if isinstance(a, list):
        return len(a)
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return int(a)
    r = pick(n, "retries")
    if isinstance(r, (int, float)) and not isinstance(r, bool):
        return 1 + int(r)
    h = pick(n, "history")
    return len(h) if isinstance(h, list) and h else 1


def was_escalated(n):
    a = _esc_attempts(n)
    if a:
        tiers = [str(pick(x, "tier")) for x in a if pick(x, "tier") is not None]
        return len(set(tiers)) > 1
    v = pick(n, "escalated")
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v > 0
    h = pick(n, "history")
    if isinstance(h, list):
        tiers = {str(pick(x, "tier")) for x in h if isinstance(x, dict) and pick(x, "tier") is not None}
        return len(tiers) > 1
    return False


def initial_output(n):
    a = _esc_attempts(n) or pick(n, "history")
    if isinstance(a, list) and a and isinstance(a[0], dict):
        return pick(a[0], "output")
    return None
    
def nonempty(x):
    return x is not None and str(x).strip() != ""


def parse_valid(dataset, scorer, pred):
    t = str(pred if pred is not None else "").strip()
    if not t:
        return False
    if scorer == "number":
        return last_number(t) is not None
    if scorer == "letter":
        return bool(re.search(r"\b[A-J]\b", t))
    if scorer == "label":
        return sum(norm(l) in norm(t) for l in LABELS.get(dataset, [])) == 1
    if scorer.startswith("exec_"):
        try:
            ast.parse(_extract_code(t))
            return True
        except SyntaxError:
            return False
    return True


def call_metrics(row, calls):
    t0, t1 = row.get("t_start"), row.get("t_end")
    if t0 is None or t1 is None:
        return {}
    mine = [c for c in calls if t0 <= c["t_start"] <= t1]
    windows = {s: row.get(f"win_{s}") for s in ("decompose", "route", "execute")}

    def stage(c):
        for s, w in windows.items():
            if w and w[0] <= c["t_start"] <= w[1]:
                return s
        return "other"

    tin = sum(c.get("input_tokens") or 0 for c in mine)
    tout = sum(c.get("output_tokens") or 0 for c in mine)
    gen_t = sum(c.get("eval_duration_s") or 0 for c in mine)
    calls_by_stage = Counter(stage(c) for c in mine)
    calls_by_model = Counter(str(c.get("model")) for c in mine)
    tokens_by_stage = defaultdict(int)
    for c in mine:
        tokens_by_stage[stage(c)] += (c.get("input_tokens") or 0) + (c.get("output_tokens") or 0)
    return {
        "model_calls": len(mine),
        "input_tokens": tin, "output_tokens": tout, "total_tokens": tin + tout,
        "inference_s": round(sum(c["t_end"] - c["t_start"] for c in mine), 2),
        "generation_s": round(gen_t, 2),
        "throughput_tok_s": round(tout / gen_t, 1) if gen_t else None,
        "failed_calls": sum((c.get("http_status") or 200) >= 400 for c in mine),
        "calls_by_stage": dict(calls_by_stage),
        "calls_by_model": dict(calls_by_model),
        "tokens_by_stage": dict(tokens_by_stage),
    }


def per_query(row, run_dir, calls, facts, claims):
    nodes, node_src = load_nodes(row, run_dir)
    deps = load_deps(row)
    by_id = {n["_id"]: n for n in nodes}
    attempted = [n for n in nodes if str(pick(n, "status", "")).lower() not in NOT_ATTEMPTED]
    succeeded = [n for n in attempted if str(pick(n, "status", "")).lower() in SUCCESS]
    retried = [n for n in attempted if n_attempts(n) > 1]
    escalated = [n for n in attempted if was_escalated(n)]

    dep_total = dep_ok = 0
    dep_method = None
    for n in attempted:
        parents = deps.get(n["_id"], [])
        if not parents:
            continue
        dep_total += 1
        inp = pick(n, "inputs")
        if isinstance(inp, dict):
            dep_method = "recorded_inputs"
            keys = {str(k): v for k, v in inp.items()}
            ok = all(p in keys and nonempty(keys[p]) for p in parents)
        else:
            dep_method = dep_method or "parent_status_proxy"
            ok = all(p in by_id
                     and str(pick(by_id[p], "status", "")).lower() in SUCCESS
                     and nonempty(pick(by_id[p], "output"))
                     for p in parents)
        dep_ok += ok

    children = {p for ps in deps.values() for p in ps}
    terminals = [i for i in deps if i not in children]
    term = by_id.get(terminals[-1]) if terminals else None
    scorer, gold, pred = row.get("scorer"), row.get("gold"), row.get("prediction")
    esc = {"terminal_escalated": None, "initial_correct": None, "pre_escalation_correct": None}
    if term is not None and row.get("correct") is not None:
        te = was_escalated(term)
        esc["terminal_escalated"] = te
        if te:
            init = initial_output(term)
            if init is not None:
                esc["initial_correct"] = score(scorer, init, gold)
                esc["pre_escalation_correct"] = esc["initial_correct"]
        else:
            esc["pre_escalation_correct"] = row["correct"]

    f = facts.get(row["id"])
    preserved = (sum(norm(x) in norm(pred) for x in f), len(f)) if f and pred is not None else (None, None)
    c = claims.get(row["id"], {})

    return {
        "id": row["id"], "dataset": row["dataset"], "status": row.get("status"),
        "completed": str(row.get("status")).lower() in SUCCESS,
        "correct": row.get("correct"),
        "parse_ok": parse_valid(row["dataset"], scorer or "", pred),
        "needs_review": bool(row.get("needs_review")),
        "n_subtasks": row.get("n_subtasks"),
        "node_source": node_src,
        "subtasks_attempted": len(attempted), "subtasks_succeeded": len(succeeded),
        "subtasks_retried": len(retried), "subtasks_escalated": len(escalated),
        "dependent_subtasks": dep_total, "dependency_inputs_ok": dep_ok,
        "dependency_method": dep_method,
        **esc,
        "facts_preserved": preserved[0], "facts_required": preserved[1],
        "claims_verifiable": c.get("verifiable_claims"),
        "claims_unsupported": c.get("unsupported_claims"),
        "decompose_s": (row["win_decompose"][1] - row["win_decompose"][0]) if row.get("win_decompose") else None,
        "route_s": (row["win_route"][1] - row["win_route"][0]) if row.get("win_route") else None,
        "execute_s": (row["win_execute"][1] - row["win_execute"][0]) if row.get("win_execute") else None,
        "end_to_end_s": row.get("total_wall_s"),
        **call_metrics(row, calls),
        "decomp_model": row.get("decomp_model"), "combiner": row.get("combiner"),
        "error_type": (row.get("error") or "").split(":")[0] or None,
    }


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["dataset"]].append(r)
    out = []
    for ds, rs in sorted(groups.items()) + [("ALL", rows)]:
        n = len(rs)
        scored = [r for r in rs if r["correct"] is not None]
        att = sum(r["subtasks_attempted"] for r in rs)
        pre = [r for r in rs if r["pre_escalation_correct"] is not None]
        esc_known = [r for r in rs if r["terminal_escalated"] and r["initial_correct"] is not None]
        init_wrong = [r for r in esc_known if not r["initial_correct"]]
        init_right_all = [r for r in rs if r["pre_escalation_correct"]]
        unnecessary = [r for r in esc_known if r["initial_correct"]]
        fr = [r for r in rs if r["facts_required"]]
        cl = [r for r in rs if r["claims_verifiable"]]
        out.append({
            "dataset": ds, "queries": n,
            "task_accuracy_pct": pct(sum(bool(r["correct"]) for r in scored), len(scored)),
            "scored_queries": len(scored),
            "completion_rate_pct": pct(sum(r["completed"] for r in rs), n),
            "failure_rate_pct": pct(sum(not r["completed"] for r in rs), n),
            "parse_success_pct": pct(sum(r["parse_ok"] for r in rs), n),
            "needs_review_pct": pct(sum(r["needs_review"] for r in rs), n),
            "subtasks_attempted": att,
            "subtask_completion_pct": pct(sum(r["subtasks_succeeded"] for r in rs), att),
            "retry_rate_pct": pct(sum(r["subtasks_retried"] for r in rs), att),
            "dependency_availability_pct": pct(sum(r["dependency_inputs_ok"] for r in rs),
                                               sum(r["dependent_subtasks"] for r in rs)),
            "escalation_rate_pct": pct(sum(r["subtasks_escalated"] for r in rs), att),
            "escalation_repair_pct": pct(sum(bool(r["correct"]) for r in init_wrong), len(init_wrong)),
            "false_escalation_pct": pct(len(unnecessary), len(init_right_all)),
            "accuracy_before_escalation_pct": pct(sum(bool(r["pre_escalation_correct"]) for r in pre), len(pre)),
            "accuracy_after_escalation_pct": pct(sum(bool(r["correct"]) for r in pre), len(pre)),
            "info_preservation_pct": pct(sum(r["facts_preserved"] for r in fr), sum(r["facts_required"] for r in fr)),
            "unsupported_claim_pct": pct(sum(r["claims_unsupported"] or 0 for r in cl), sum(r["claims_verifiable"] for r in cl)),
            "avg_input_tokens": mean([r.get("input_tokens") for r in rs]),
            "avg_output_tokens": mean([r.get("output_tokens") for r in rs]),
            "avg_total_tokens": mean([r.get("total_tokens") for r in rs]),
            "avg_model_calls": mean([r.get("model_calls") for r in rs]),
            "throughput_tok_s": (round(sum(r.get("output_tokens") or 0 for r in rs)
                                       / sum(r.get("generation_s") or 0 for r in rs), 1)
                                 if sum(r.get("generation_s") or 0 for r in rs) else None),
            "inference_s_p50": quantile([r.get("inference_s") for r in rs], 50),
            "inference_s_p95": quantile([r.get("inference_s") for r in rs], 95),
            "end_to_end_s_p50": quantile([r["end_to_end_s"] for r in rs], 50),
            "end_to_end_s_p95": quantile([r["end_to_end_s"] for r in rs], 95),
            "decompose_s_p50": quantile([r["decompose_s"] for r in rs], 50),
            "execute_s_p50": quantile([r["execute_s"] for r in rs], 50),
        })
        if r_ := pre:
            a, b = out[-1]["accuracy_before_escalation_pct"], out[-1]["accuracy_after_escalation_pct"]
            out[-1]["net_escalation_gain_pts"] = round(b - a, 1) if a is not None and b is not None else None
    return out


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def compare(dir_a, dir_b):
    ra = {r["id"]: r for r in latest_rows(Path(dir_a) / "results.jsonl")}
    rb = {r["id"]: r for r in latest_rows(Path(dir_b) / "results.jsonl")}
    ids = sorted(i for i in set(ra) & set(rb)
                 if ra[i].get("correct") is not None and rb[i].get("correct") is not None)
    if not ids:
        print("no shared scored queries")
        return
    same_plan = sum(load_deps(ra[i]) == load_deps(rb[i]) and load_deps(ra[i]) != {} for i in ids)
    a_ok = sum(bool(ra[i]["correct"]) for i in ids)
    b_ok = sum(bool(rb[i]["correct"]) for i in ids)
    b_only = sum(bool(rb[i]["correct"]) and not ra[i]["correct"] for i in ids)
    a_only = sum(bool(ra[i]["correct"]) and not rb[i]["correct"] for i in ids)
    print(f"\n== compare: A={dir_a}  B={dir_b}  ({len(ids)} shared queries) ==")
    print(f"accuracy A={pct(a_ok, len(ids))}%  B={pct(b_ok, len(ids))}%  "
          f"B-A={round(pct(b_ok, len(ids)) - pct(a_ok, len(ids)), 1)} pts")
    print(f"B fixed {b_only}, B broke {a_only}, identical plan graphs {same_plan}/{len(ids)}")
    if same_plan < len(ids):
        print("warning: plans differ, so the difference mixes decomposition and Combiner effects")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--calls", help="ollama_meter.py log (calls.jsonl)")
    ap.add_argument("--facts", help="jsonl: {id, required_facts: [...]}")
    ap.add_argument("--claims", help="jsonl: {id, verifiable_claims, unsupported_claims}")
    ap.add_argument("--compare", action="store_true", help="compare exactly two run dirs (A=baseline, B=variant)")
    args = ap.parse_args()

    calls = read_jsonl(args.calls)
    facts = {r["id"]: r["required_facts"] for r in read_jsonl(args.facts)}
    claims = {r["id"]: r for r in read_jsonl(args.claims)}

    for d in map(Path, args.run_dirs):
        rows = [per_query(r, d, calls, facts, claims) for r in latest_rows(d / "results.jsonl")]
        summary = summarize(rows)
        write_csv(d / "eval_per_query.csv", rows)
        write_csv(d / "eval_summary.csv", summary)
        print(f"\n== {d} ==")
        for s in summary:
            print(json.dumps({k: v for k, v in s.items() if v is not None}))
        if not any(r["node_source"] for r in rows):
            print("note: no per-subtask records found; subtask/retry/escalation/dependency metrics are empty")
        if calls and not any(r.get("model_calls") for r in rows):
            print("note: no meter calls matched these queries; check OLLAMA_HOST routing and t_start/t_end")
        methods = Counter(r["dependency_method"] for r in rows if r["dependency_method"])
        if methods:
            print("dependency check method:", dict(methods))

    if args.compare and len(args.run_dirs) == 2:
        compare(*args.run_dirs)


if __name__ == "__main__":
    main()