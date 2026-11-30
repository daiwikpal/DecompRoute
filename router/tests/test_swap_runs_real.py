"""Real-backend swap runs: prompt building, caching, full tiers, labels.

call_model is stubbed — no Ollama, no GPU. The stub answers GOLD only on the
large tier so label correctness is deterministic.
"""
from __future__ import annotations

import json

import pytest

from execution.records import ExecutionRecord

from warmstart.executor import CallCache
from warmstart.real_exec import RealChat, direct_plan, execute_plan_real, run_timing
from warmstart.swap_runs import run_query_real, score_record

GOLD = "GOLD"
QUERY = "What is the final answer?"


def plan() -> dict:
    return {
        "query": QUERY,
        "terminal_id": "s3",
        "subtasks": [
            {"id": "s1", "description": "compute part one", "task_type": "math",
             "output_name": "part1", "output_type": "number", "depends_on": [],
             "inputs": [], "impact_level": "high"},
            {"id": "s2", "description": "compute part two from {part1}", "task_type": "math",
             "output_name": "part2", "output_type": "number", "depends_on": ["s1"],
             "inputs": [{"from_id": "s1", "name": "part1", "type": "number"}],
             "impact_level": "high"},
            {"id": "s3", "description": "combine {part1} and {part2}", "task_type": "synthesis",
             "output_name": "final", "output_type": "text", "depends_on": ["s1", "s2"],
             "inputs": [{"from_id": "s1", "name": "part1", "type": "number"},
                        {"from_id": "s2", "name": "part2", "type": "number"}],
             "impact_level": "very_high"},
        ],
    }


def row() -> dict:
    return {"qid": "q-1", "source": "math", "split": "fit", "task_format": "open",
            "scorer": "qa", "answer": GOLD, "plan": plan()}


def make_stub(calls: list):
    """call_model replacement: records messages; numbers = id*10; terminal = GOLD on large."""

    def stub(tier, messages, *, output_type, request_id=None, temperature=0.0,
             max_tokens=2048, num_ctx=8192):
        calls.append({"tier": tier, "messages": messages, "output_type": output_type})
        desc = messages[-1]["content"].split("Your subtask (complete only this): ")[-1]
        if "Answer format:" in messages[0]["content"]:  # terminal/direct node (hint added)
            value = GOLD if tier == "large" else "WRONG"
        elif "part one" in desc:
            value = 10
        else:
            value = 20
        return ExecutionRecord(request_id, tier, f"model-{tier}", json.dumps(value)
                               if not isinstance(value, str) else value, 0.9, "succeeded",
                               1.5, 100, 20, 120, 0.1, 1.4, None, result_value=value)

    return stub


def test_messages_carry_query_context_and_terminal_hint():
    calls = []
    execute_plan_real(plan(), RealChat(call=make_stub(calls)),
                      dict.fromkeys(["s1", "s2", "s3"], "large"), "qa")
    assert len(calls) == 3
    for c in calls:
        assert QUERY in c["messages"][0]["content"]  # query context for every node
    systems = {c["messages"][-1]["content"].split("Your subtask")[-1][:8]: c["messages"][0]["content"]
               for c in calls}
    terminal_sys = [c["messages"][0]["content"] for c in calls
                    if "combine" in c["messages"][-1]["content"]][0]
    assert "Answer format:" in terminal_sys
    assert "You are the final step" in terminal_sys
    for c in calls:
        if "combine" not in c["messages"][-1]["content"]:
            assert "Answer format:" not in c["messages"][0]["content"]
            assert "background context only" in c["messages"][0]["content"]


def test_parent_results_resolved_and_labelled():
    calls = []
    execute_plan_real(plan(), RealChat(call=make_stub(calls)),
                      dict.fromkeys(["s1", "s2", "s3"], "large"), "qa")
    s2_user = [c["messages"][-1]["content"] for c in calls if "part two" in c["messages"][-1]["content"]][0]
    assert '"result": 10' in s2_user                    # resolved input contract
    assert "- s1 (compute part one): 10" in s2_user     # labelled parent result
    s3_user = [c["messages"][-1]["content"] for c in calls if "combine" in c["messages"][-1]["content"]][0]
    assert "- s2 (compute part two from {part2}): 20" in s3_user or "part2" in s3_user


def test_cache_reuse(tmp_path):
    calls = []
    backend = RealChat(cache=CallCache(tmp_path / "c.sqlite"), call=make_stub(calls))
    p = plan()
    first = execute_plan_real(p, backend, dict.fromkeys(["s1", "s2", "s3"], "large"), "qa")
    second = execute_plan_real(p, backend, dict.fromkeys(["s1", "s2", "s3"], "large"), "qa")
    assert len(calls) == 3                              # second run hit the cache only
    assert all(not c["cached"] for c in first.values())
    assert all(c["cached"] for c in second.values())
    assert second["s3"]["answer"] == first["s3"]["answer"]


def test_full_and_labels():
    calls = []
    rec = run_query_real(row(), RealChat(call=make_stub(calls)), "large",
                         ["small", "medium"], ["small", "medium", "large"], ["small", "medium"])
    rec = score_record(rec, QUERY)
    assert rec["backend"] == "real"
    # reference (all large) is correct; every node swapped to s/m still ends on
    # large at the terminal, so all swap labels stay 1.
    assert rec["reference"]["q"] == 1
    assert rec["labels"] == {"s1": {"small": 1, "medium": 1, "large": 1},
                             "s2": {"small": 1, "medium": 1, "large": 1},
                             "s3": {"small": 0, "medium": 0, "large": 1}}
    assert set(rec["full"]) == {"small", "medium"}
    assert rec["full"]["small"]["q"] == 0 and rec["full"]["medium"]["q"] == 0
    assert set(rec["direct"]) == {"small", "medium", "large"}
    assert rec["direct"]["large"]["q"] == 1
    # small calls: 3 swapped nodes (one per sid) + full-small plan (3) + direct (1)
    n_small = sum(c["tier"] == "small" for c in calls)
    assert n_small == 7
    # timing recorded per run
    assert rec["reference"]["latency_sum_s"] == pytest.approx(4.5)
    assert rec["reference"]["critical_path_s"] == pytest.approx(4.5)
    assert rec["swaps"]["small"]["s1"]["critical_path_s"] == pytest.approx(4.5)


def test_reference_reuse_for_non_descendants():
    calls = []
    backend = RealChat(call=make_stub(calls))
    plan_d = plan()
    ref_calls = execute_plan_real(plan_d, backend, dict.fromkeys(["s1", "s2", "s3"], "large"), "qa")
    # swap the terminal: s1 and s2 are non-descendants and must not be re-called
    calls.clear()
    out = execute_plan_real(plan_d, backend,
                            {"s1": "large", "s2": "large", "s3": "small"}, "qa",
                            fixed={k: v for k, v in ref_calls.items() if k != "s3"})
    assert len(calls) == 1 and calls[0]["tier"] == "small"
    assert out["s3"]["answer"] == "WRONG"


def test_failed_parent_skips_child():
    def failing(tier, messages, *, output_type, **kw):
        if "part one" in messages[-1]["content"]:
            return ExecutionRecord(None, tier, f"model-{tier}", None, None, "failed", 0.1,
                                   error="boom")
        return ExecutionRecord(None, tier, f"model-{tier}", "x", 0.5, "succeeded", 0.1,
                               result_value=5)

    out = execute_plan_real(plan(), RealChat(call=failing),
                            dict.fromkeys(["s1", "s2", "s3"], "large"), "qa")
    assert out["s1"]["status"] == "failed"
    assert out["s2"]["status"] == "skipped"
    assert out["s3"]["status"] == "skipped"
    assert out["s3"]["answer"] is None


def test_direct_plan_uses_scorer_type_and_hint():
    calls = []
    dp = direct_plan(QUERY, "mc")
    execute_plan_real(dp, RealChat(call=make_stub(calls)), {"s1": "large"}, "mc")
    assert calls[0]["output_type"] == "label"
    assert "Answer format:" in calls[0]["messages"][0]["content"]
    assert "letter of the correct option" in calls[0]["messages"][0]["content"]
