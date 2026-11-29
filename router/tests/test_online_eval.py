"""Online eval: frozen never updates, adaptive updates from feedback, replay.

execute_workflow and the router are stubbed — no GPU, no Ollama.
"""
from __future__ import annotations

import json
from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pytest

from warmstart import online_eval
from warmstart.decompose_pool import read_jsonl


def plan(q="2+2=?"):
    return {"query": q, "terminal_id": "s1",
            "subtasks": [{"id": "s1", "description": q, "output_type": "number",
                          "depends_on": [], "inputs": [], "impact_level": "low"}]}


def row(i):
    return {"qid": f"q{i}", "source": "gsm8k", "split": "test", "scorer": "numeric",
            "answer": "4", "plan": plan()}


def write_plans(tmp_path, n=6):
    p = tmp_path / "plans.jsonl"
    with open(p, "w") as f:
        for i in range(n):
            f.write(json.dumps(row(i)) + "\n")
    return p


class FakeDecision:
    def __init__(self, tier):
        self.tier, self.forced = tier, False
        self.p = {"small": 0.6, "medium": 0.5, "large": 0.7}
        self.utility = dict(self.p)
        self.x = np.array([1.0, 2.0])


class FakeRouter:
    def __init__(self):
        self.updates = []

    def route_plan(self, p):
        return {s["id"]: FakeDecision("small") for s in p["subtasks"]}

    def update_arms(self, decisions, items):
        self.updates.append(list(items))

    class bandit:  # pragma: no cover - only used by checkpoint path
        @staticmethod
        def save(path):
            path.write_bytes(b"npz")


def fake_workflow(correct=True, combiner=False):
    def run(p, tiers, **kw):
        assert kw["include_query_context"] == "all"
        assert kw["enable_combiner"] is combiner
        assert kw["max_concurrent_nodes"] == 1
        assert kw["answer_format"] == "numeric"
        for lvl in ("low", "high", "very_high"):
            resolved = kw["escalation_policy"].resolve({"impact_level": lvl}, "small")
            assert resolved.max_escalations == 0
            assert resolved.cross_check is False
            assert resolved.review_every_success is True
        return {
            "final_answer": 4 if correct else 5,
            "router_feedback": {"s1": {"is_correct": correct, "confidence": 0.8}},
            "node_results": {"s1": {
                "status": "succeeded",
                "execution_route": "combiner" if combiner else "ordinary_executor",
                "escalation": {"attempts": [
                    {"purpose": "execution", "tier": "small",
                     "supervision": {"router_feedback":
                                     {"is_correct": correct, "confidence": 0.8}}},
                ]}}},
            "executions": [{"tier": "small", "model": "m", "prompt_tokens": 10,
                            "completion_tokens": 5, "latency_s": 1.0},
                           {"tier": "reviewer", "model": "g", "prompt_tokens": 20,
                            "completion_tokens": 3, "latency_s": 0.5}],
            "accounting": {"complete": True, "workflow_wall_clock_s": 1.5},
            "status": "succeeded",
        }
    return run


def args(tmp_path, plans, mode, out, escalation="off", combiner=False):
    return Namespace(plans=plans, split="test", bandit_dir=None, features_dir=None,
                     mode=mode, alpha=0.0, seed=0, limit=None, out=out,
                     checkpoint_dir=None, escalation=escalation, combiner=combiner)


def test_combiner_nodes_do_not_update_router(tmp_path):
    router = FakeRouter()
    out = tmp_path / "adaptive.jsonl"
    online_eval.eval_run(
        args(tmp_path, write_plans(tmp_path), "adaptive", out, combiner=True),
        router=router, execute_workflow=fake_workflow(combiner=True),
    )
    assert router.updates == []
    recs = read_jsonl(out)
    assert recs and all(r["combiner_enabled"] and r["combiner_node_ids"] == ["s1"] for r in recs)


def test_frozen_never_updates(tmp_path):
    router = FakeRouter()
    out = tmp_path / "frozen.jsonl"
    online_eval.eval_run(args(tmp_path, write_plans(tmp_path), "frozen", out),
                         router=router, execute_workflow=fake_workflow())
    assert router.updates == []
    recs = read_jsonl(out)
    assert len(recs) == 6 and all(r["correct"] == 1 for r in recs)
    r = recs[0]
    assert r["tiers"] == {"s1": "small"}
    assert r["updates"] == [{"sid": "s1", "tier": "small", "reward": 1.0,
                             "source": "assigned", "confidence": 0.8}]
    assert r["decisions"]["s1"]["x"] == [1.0, 2.0]
    assert len(r["executions"]) == 2 and r["accounting_complete"] is True


def test_adaptive_updates_with_rewards(tmp_path):
    router = FakeRouter()
    out = tmp_path / "adaptive.jsonl"
    online_eval.eval_run(args(tmp_path, write_plans(tmp_path), "adaptive", out),
                         router=router, execute_workflow=fake_workflow())
    assert len(router.updates) == 6
    assert router.updates[0] == [{"sid": "s1", "tier": "small", "reward": 1.0,
                                  "source": "assigned", "confidence": 0.8}]


def test_forced_and_combiner_feedback_skipped(tmp_path):
    router = FakeRouter()
    out = tmp_path / "a.jsonl"
    # force the decision: build_router_rewards must skip it
    d = FakeDecision("small")
    d.forced = True
    router.route_plan = lambda p: {"s1": d}
    online_eval.eval_run(args(tmp_path, write_plans(tmp_path, 2), "adaptive", out),
                         router=router, execute_workflow=fake_workflow())
    assert router.updates == []                      # forced -> no item -> no update
    recs = read_jsonl(out)
    assert recs[0]["updates"] == [] and recs[0]["skipped"]["s1"] == "no_conclusive_review"


def test_resume_replays_updates(tmp_path):
    plans = write_plans(tmp_path)
    out = tmp_path / "a.jsonl"
    a = args(tmp_path, plans, "adaptive", out)
    online_eval.eval_run(a, router=FakeRouter(), execute_workflow=fake_workflow())
    recs = read_jsonl(out)
    assert len(recs) == 6
    # resume with 3 new rows appended to plans
    with open(plans, "a") as f:
        f.write(json.dumps(row(99)) + "\n")
    r2 = FakeRouter()
    online_eval.eval_run(a, router=r2, execute_workflow=fake_workflow())
    # replayed the 6 saved updates, then 1 new question -> 7 updates total
    assert len(r2.updates) == 7
    assert len(read_jsonl(out)) == 7


def test_summary_math(tmp_path):
    def rec(qid, verdict, correct):
        return {
            "qid": qid, "source": "gsm8k", "tiers": {"s1": "small"},
            "correct": correct, "final": "4",
            "updates": [{"sid": "s1", "tier": "small",
                         "reward": 1.0 if verdict else 0.0,
                         "source": "assigned", "confidence": 0.9}],
            "executions": [
                {"tier": "small", "prompt_tokens": 100, "completion_tokens": 50, "latency_s": 2.0},
                {"tier": "reviewer", "prompt_tokens": 40, "completion_tokens": 10, "latency_s": 1.0},
            ],
            "wall_clock_s": 3.0, "accounting_complete": True,
        }

    # one record per confusion cell: tp (pred 1, label 1), fp (1, 0), tn (0, 0), fn (0, 1)
    recs = [rec("tp", True, 1), rec("fp", True, 0), rec("tn", False, 0), rec("fn", False, 0)]
    labels = {}
    for qid, lab in [("tp", 1), ("fp", 0), ("tn", 0), ("fn", 1)]:
        labels[(qid, "s1", "small")] = lab
        labels[(qid, "s1", "medium")] = 1
        labels[(qid, "s1", "large")] = 0
    s = online_eval.summarize(recs, labels)
    assert s["accuracy"] == 0.25
    assert s["tokens_total"]["task"]["prompt_tokens"] == 400
    assert s["tokens_total"]["reviewer"]["prompt_tokens"] == 160
    assert s["tokens_per_q"]["task"] == {"input": 100.0, "output": 50.0, "total": 150.0}
    assert s["tokens_per_q"]["reviewer"] == {"input": 40.0, "output": 10.0, "total": 50.0}
    # params(B) x tokens / 1000 per question: task 4*150/1000, reviewer 12*50/1000
    assert s["params_x_tokens_k_per_q"] == {"task": 0.6, "reviewer": 0.6}
    assert s["wall_mean_s"] == 3.0 and s["wall_p50_s"] == 3.0
    assert s["throughput_tok_per_s"] == pytest.approx(240 / 12)
    # verdict agrees with final correctness on tp/tn/fn (only fp's True differs)
    assert s["supervisor"]["agree_with_final_correctness"] == 0.75
    assert s["supervisor"]["confusion_vs_swap_label"] == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}
    assert s["supervisor"]["agree_with_swap_label"] == 0.5
    # labels disagree across tiers on every record; chosen small is right on tp/fn
    assert s["router_calls"] == {"good": 2, "bad": 2, "n_agree": 0}
    assert s["tier_mix_per_50"] == [{"small": 1.0, "medium": 0.0, "large": 0.0}]


def test_replay_applies_escalated_items(tmp_path):
    def wf(p, tiers, **kw):
        return {
            "final_answer": 4,
            "node_results": {"s1": {
                "status": "succeeded",
                "escalation": {"attempts": [
                    {"purpose": "execution", "tier": "small",
                     "supervision": {"router_feedback":
                                     {"is_correct": False, "confidence": 0.9}}},
                    {"purpose": "execution", "tier": "medium",
                     "supervision": {"router_feedback":
                                     {"is_correct": True, "confidence": 0.6}}},
                ]}}},
            "executions": [], "accounting": {"complete": True},
            "status": "succeeded",
        }

    plans = write_plans(tmp_path, 2)
    out = tmp_path / "a.jsonl"
    a = args(tmp_path, plans, "adaptive", out, escalation="on")
    online_eval.eval_run(a, router=FakeRouter(), execute_workflow=wf)
    recs = read_jsonl(out)
    assert len(recs[0]["updates"]) == 2          # small assigned + medium escalated
    r2 = FakeRouter()
    online_eval.eval_run(a, router=r2, execute_workflow=wf)
    # resume replays the 4 saved items (2 questions x 2 items), none re-run
    replayed = sum(len(u) for u in r2.updates)
    assert replayed == 4
