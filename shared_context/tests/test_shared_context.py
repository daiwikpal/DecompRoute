import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from decomposer import PlanDraft, build_plan, repair_draft
from router import Decision
from shared_context import SharedContext

try:
    import ollama  # noqa: F401
except ImportError:  # the executor imports it at load time; the tests never call a real model
    sys.modules["ollama"] = SimpleNamespace(Client=lambda **kw: None)
import execution.model_client
from executor import execute_workflow

QUERY = "test question"


def diamond_plan():
    # s1 -> (s2, s3) -> s4
    d = PlanDraft.model_validate(
        {
            "subtasks": [
                {
                    "id": sid,
                    "description": f"do {sid}",
                    "task_type": "arithmetic",
                    "output_name": f"out_{sid}",
                    "output_type": "number",
                    "depends_on": deps,
                    "complexity": 2,
                }
                for sid, deps in [("s1", []), ("s2", ["s1"]), ("s3", ["s1"]), ("s4", ["s2", "s3"])]
            ]
        }
    )
    d, _ = repair_draft(QUERY, d, 6)
    return build_plan(QUERY, d)


@pytest.fixture
def ctx(tmp_path):
    return SharedContext.create(diamond_plan(), run_dir=tmp_path)


def test_create_writes_json_file(ctx):
    on_disk = json.loads(ctx.path.read_text())
    assert on_disk["query"] == QUERY
    assert on_disk["plan"]["terminal_id"] == "s4"
    assert [s["id"] for s in on_disk["plan"]["subtasks"]] == ["s1", "s2", "s3", "s4"]


def test_accepts_plan_as_dict(tmp_path):
    plan = diamond_plan().model_dump(mode="json")
    ctx = SharedContext.create(plan, run_dir=tmp_path)
    assert ctx.subtask("s4")["inputs"][0]["name"] == "out_s2"


def test_from_decomposition_keeps_planner_usage(tmp_path):
    result = SimpleNamespace(
        plan=diamond_plan(), prompt_tokens=500, completion_tokens=200, latency_s=2.123456, repairs=["r1"]
    )
    ctx = SharedContext.from_decomposition(result, run_dir=tmp_path)
    assert ctx.data["decomposition"] == {
        "prompt_tokens": 500,
        "completion_tokens": 200,
        "latency_s": 2.1235,
        "repairs": ["r1"],
    }


def test_round_trips_through_file(ctx):
    other = SharedContext.load(ctx.path)
    assert other.data == ctx.data
    assert other.terminal_id == "s4"
    assert other.subtask("s1")["impact_level"] == "very_high"


def test_unknown_subtask_raises(ctx):
    with pytest.raises(KeyError):
        ctx.subtask("nope")


def decision(sid, tier):
    p = {"small": 0.5, "medium": 0.6, "large": 0.7}
    return Decision(sid=sid, tier=tier, model=f"model-{tier}", p=p, utility=p, forced=False, x=np.zeros(3))


def test_routing_starts_empty(ctx):
    assert ctx.data["routing"] is None
    with pytest.raises(RuntimeError):
        ctx.tiers()


def test_record_routing_from_decisions(ctx):
    tiers = {"s1": "small", "s2": "small", "s3": "medium", "s4": "large"}
    router = SimpleNamespace(lam=0.15, force_large=("terminal",))
    ctx.record_routing({sid: decision(sid, t) for sid, t in tiers.items()}, router)

    other = SharedContext.load(ctx.path)
    assert other.tiers() == tiers
    assert other.data["routing"]["lam"] == 0.15
    assert other.data["routing"]["force_large"] == ["terminal"]
    s3 = other.data["routing"]["decisions"]["s3"]
    assert s3["model"] == "model-medium"
    assert s3["p"]["large"] == 0.7
    assert "x" not in s3


def test_record_routing_from_tier_names(ctx):
    tiers = {"s1": "small", "s2": "medium", "s3": "medium", "s4": "large"}
    ctx.record_routing(tiers)
    assert SharedContext.load(ctx.path).tiers() == tiers
    assert ctx.data["routing"]["lam"] is None


def test_record_routing_must_cover_every_subtask(ctx):
    with pytest.raises(ValueError):
        ctx.record_routing({"s1": "small", "s2": "small", "s3": "small"})
    with pytest.raises(ValueError):
        ctx.record_routing({"s1": "small", "s2": "small", "s3": "small", "s4": "small", "s9": "small"})


class FakeOllama:
    """Answers every call with a value of the type the executor's schema asks for."""

    def chat(self, model, messages, format, **kw):
        value = {"number": 7, "string": "x", "array": [], "boolean": True}[format["properties"]["result"]["type"]]
        return {
            "message": {"content": json.dumps({"result": value, "confidence": 0.95})},
            "done_reason": "stop",
            "prompt_eval_count": 50,
            "eval_count": 8,
        }


@pytest.fixture
def workflow_result(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(execution.model_client, "_CLIENT", FakeOllama())
    ctx.record_routing({"s1": "small", "s2": "small", "s3": "medium", "s4": "large"})
    return execute_workflow(ctx.plan, ctx.tiers(), output_dir=tmp_path / "workflows")


def test_execution_starts_empty(ctx):
    assert ctx.data["execution"] is None


def test_record_execution_summary(ctx, workflow_result):
    ctx.record_execution(workflow_result)
    ex = SharedContext.load(ctx.path).data["execution"]

    assert ex["status"] == "succeeded"
    assert ex["final_answer"] == 7
    assert ex["outputs"] == {"s1": 7, "s2": 7, "s3": 7, "s4": 7}
    assert set(ex["subtasks"]) == {"s1", "s2", "s3", "s4"}
    s3 = ex["subtasks"]["s3"]
    assert s3["initial_tier"] == "medium"
    assert s3["final_tier"] == "medium"
    assert s3["confidence"] == 0.95
    assert ex["accounting"]["model_call_count"] >= 4
    # the full record is not copied in
    assert "executions" not in ex and "node_results" not in ex


def test_record_execution_points_to_executor_files(ctx, workflow_result):
    ctx.record_execution(workflow_result)
    files = ctx.data["execution"]["files"]

    assert Path(files["summary"]).name == "workflow_summary.json"
    assert Path(files["final_answer"]).name == "final_answer.json"
    assert Path(files["run_dir"]) == Path(files["summary"]).parent
    for path in [files["summary"], files["final_answer"]]:
        assert Path(path).is_file()
    for sid, sub in ctx.data["execution"]["subtasks"].items():
        assert Path(sub["file"]) == Path(files["run_dir"]) / "subtasks" / f"{sid}.json"
        assert Path(sub["file"]).is_file()


def test_record_execution_without_saved_files(ctx, monkeypatch):
    monkeypatch.setattr(execution.model_client, "_CLIENT", FakeOllama())
    ctx.record_routing({"s1": "small", "s2": "small", "s3": "small", "s4": "small"})
    ctx.record_execution(execute_workflow(ctx.plan, ctx.tiers(), output_dir=None))
    ex = ctx.data["execution"]
    assert ex["files"] == {"run_dir": None, "summary": None, "final_answer": None}
    assert ex["subtasks"]["s1"]["file"] is None


def test_record_execution_rejects_other_query(ctx, workflow_result):
    with pytest.raises(ValueError):
        ctx.record_execution({**workflow_result, "query": "something else"})


def test_clear_removes_file(ctx):
    assert ctx.path.exists()
    ctx.clear()
    assert not ctx.path.exists()
