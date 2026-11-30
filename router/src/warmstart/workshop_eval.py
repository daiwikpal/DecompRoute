"""Run the router ablations on the exact context/answer-hint workshop questions."""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

COUNTS = {"gsm8k": 40, "sst2": 40, "hotpotqa": 40, "humaneval": 40,
          "math": 40, "musique": 50}
FORMATS = {"gsm8k": "numeric", "sst2": "sentiment", "hotpotqa": "qa", "humaneval": "code",
           "math": "math", "musique": "qa"}
TIERS = ("small", "medium", "large")
POLICIES = ("fixed", "frozen_v1", "frozen_v2", "adaptive_v2")


def build_pool(path: Path) -> list[dict]:
    items = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            source, qid = row["dataset"], row["id"]
            # The old terminal-only GSM8K output contains ten extra samples.
            if source not in COUNTS or (source == "gsm8k" and
                                        row["run"] == "Evaluation_terminal_no_combiner"):
                continue
            item = {"qid": qid, "source": source, "split": "test", "query": row["query"],
                    "answer": row["gold"], "scorer": FORMATS[source], "task_format": FORMATS[source]}
            if row["seed"] != "0" or row["passages"] != "True" or items.setdefault(qid, item) != item:
                raise ValueError(f"Inconsistent workshop sample: {qid}")
    if Counter(row["source"] for row in items.values()) != COUNTS:
        raise ValueError("Workshop dataset counts do not match the presentation.")
    return sorted(items.values(), key=lambda item: item["qid"])


def sandbox(program: str) -> bool:
    # No host home, worktree, credentials, GPU devices, or networking.
    bwrap, prlimit = shutil.which("bwrap"), shutil.which("prlimit")
    if not bwrap or not prlimit:
        raise RuntimeError("HumanEval requires bubblewrap and prlimit.")
    args = [
        prlimit, "--as=536870912", "--cpu=5", "--fsize=1048576", "--core=0", "--",
        bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib64", "/lib64",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp",
        "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin", "--",
        "/usr/bin/python3", "-I", "-B", "-S", "-",
    ]
    try:
        return subprocess.run(args, input=program, text=True, timeout=10, check=False,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def score_answer(fmt, gold, pred, _query):
    if pred is None:
        return None
    from Evaluations.run_benchmark import _extract_code, score

    if fmt != "code":
        return score({"numeric": "number", "math": "string", "qa": "contains",
                      "sentiment": "label"}[fmt], pred, gold)
    spec = json.loads(gold)
    entry = spec["entry_point"]
    code = _extract_code(pred)
    if f"def {entry}" not in code:
        code = spec["prompt"] + code
    return sandbox(f"{code}\n\n{spec['test']}\n\ncheck({entry})\n")


def run_fixed(row, chat):
    from .real_exec import direct_plan, execute_plan_real

    plan, fmt = row["plan"], row["scorer"]
    direct = direct_plan(plan["query"], fmt)
    if fmt in ("sentiment", "code"):
        direct["subtasks"][0]["output_type"] = {"sentiment": "label", "code": "code"}[fmt]
    variants = {}
    for prefix, graph in (("direct", direct), ("full", plan)):
        for tier in TIERS:
            start = time.perf_counter()
            calls = execute_plan_real(graph, chat, {s["id"]: tier for s in graph["subtasks"]}, fmt)
            wall = time.perf_counter() - start
            terminal = calls[graph["terminal_id"]]
            final = terminal["answer"] if terminal["status"] == "succeeded" else None
            variants[f"{prefix}_{tier}"] = {
                "final": final, "correct": score_answer(fmt, row["answer"], final, plan["query"]),
                "executions": list(calls.values()), "execution_wall_s": wall,
            }
    return variants


def run(policy, pool, plans, out):
    from .decompose_pool import file_sha256, read_jsonl
    from .online_eval import default_execute_workflow, replay_updates, run_question
    from .real_exec import RealChat
    from router import Router

    items = {r["qid"]: r for r in read_jsonl(pool)}
    if Counter(r["source"] for r in items.values()) != COUNTS:
        raise ValueError("Incomplete sample manifest")
    by_id = {r["qid"]: r for r in read_jsonl(plans)}
    if by_id.keys() != items.keys() or any(
        (p["plan"]["query"], p["answer"], p["scorer"])
        != (items[qid]["query"], items[qid]["answer"], items[qid]["scorer"])
        for qid, p in by_id.items()
    ):
        raise ValueError("Plans do not match the workshop sample manifest")
    if not sandbox("assert sum([1, 2]) == 3") or sandbox("raise RuntimeError"):
        raise RuntimeError("HumanEval sandbox preflight failed; refusing unsafe scoring.")

    ids = sorted(items)
    random.Random(0).shuffle(ids)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = read_jsonl(out)
    stamp = file_sha256(plans)
    if ([r["qid"] for r in records] != ids[:len(records)]
            or any(r["policy"] != policy or r["plans_sha256"] != stamp for r in records)):
        raise ValueError(f"Resume mismatch in {out}; use a fresh output file.")
    if policy == "fixed":
        chat = RealChat()
    else:
        original = policy == "frozen_v1"
        router = Router.load(
            bandit_dir="data/bandit" if original else "data/v2/bandit_allnode",
            features_dir="data/features" if original else "data/v2/features_allnode",
            alpha=0,
        )
        execute = default_execute_workflow()
        if policy == "adaptive_v2":
            replay_updates(router, records)
    with out.open("a") as handle:
        for position, qid in enumerate(ids[len(records):], len(records) + 1):
            row = by_id[qid]
            if policy == "fixed":
                result = {"variants": run_fixed(row, chat)}
            else:
                result = run_question(
                    row, router, execute, None, combiner=True, score_answer=score_answer,
                )
                if policy == "adaptive_v2":
                    replay_updates(router, [result])
            result.update(qid=qid, source=row["source"], policy=policy, plans_sha256=stamp,
                          position=position, planner_calls=row["calls"])
            handle.write(json.dumps(result) + "\n")
            handle.flush()
            if position % 10 == 0:
                print(f"{policy}: {position}/{len(ids)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pool", *POLICIES))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--plans", type=Path)
    args = parser.parse_args()
    if args.phase == "pool":
        items = build_pool(args.source)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as handle:
            for item in items:
                handle.write(json.dumps(item) + "\n")
        print(Counter(row["source"] for row in items))
    else:
        run(args.phase, args.pool, args.plans, args.out)


if __name__ == "__main__":
    main()
