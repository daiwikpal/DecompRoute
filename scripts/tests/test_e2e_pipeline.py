from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import e2e_pipeline as e2e


class FakeDecision:
    def __init__(self, sid: str, tier: str = "small", forced: bool = False):
        self.sid = sid
        self.tier = tier
        self.model = f"fake-{tier}"
        self.p = {"small": 0.8, "medium": 0.7, "large": 0.6}
        self.utility = dict(self.p)
        self.forced = forced

    def to_dict(self):
        return {"sid": self.sid, "tier": self.tier, "model": self.model,
                "p": self.p, "utility": self.utility, "forced": self.forced}


class FakeRouter:
    def __init__(self, plan):
        self.plan = plan
        self.updated = None

    def route_plan(self, plan):
        return {node["id"]: FakeDecision(node["id"], forced=(node["id"] == "s1"))
                for node in plan["subtasks"]}

    def update(self, decisions, rewards):  # legacy API, kept for compat
        self.updated = dict(rewards)

    def update_arms(self, decisions, items):
        self.updated = list(items)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake-bandit-checkpoint")


def _plan(include_synthesis=False):
    subtasks = [
        {"id": "s1", "description": "Calculate first branch", "task_type": "arithmetic", "depends_on": []},
        {"id": "s2", "description": "Calculate second branch", "task_type": "arithmetic", "depends_on": []},
    ]
    task_type = "synthesis" if include_synthesis else "reasoning"
    subtasks.append({"id": "s3", "description": "Combine results", "task_type": task_type,
                     "depends_on": ["s1", "s2"]})
    return {"query": e2e.DEFAULT_QUERY, "subtasks": subtasks, "terminal_id": "s3"}


def _dependencies(include_synthesis=False):
    plan = _plan(include_synthesis)
    decomposition = SimpleNamespace(plan=plan, is_fallback=False, repairs=[], calls=[],
                                    prompt_tokens=0, completion_tokens=0, latency_s=0.0)
    decomposer = SimpleNamespace(config=SimpleNamespace(model="fake-decomposer"),
                                 decompose=lambda query: decomposition)
    router = FakeRouter(plan)
    calls = {}

    def execute_workflow(plan_arg, tiers, **kwargs):
        calls["execute_kwargs"] = kwargs
        node_results = {node["id"]: {"execution_route": "model"}
                        for node in plan_arg["subtasks"]}
        if kwargs.get("enable_combiner"):
            node_results["s3"] = {"execution_route": "combiner"}
        # supervised attempts: s2 fails on small then succeeds on medium
        node_results["s2"] = {
            "execution_route": "model",
            "escalation": {"attempts": [
                {"purpose": "execution", "tier": "small",
                 "supervision": {"router_feedback": {"is_correct": False, "confidence": 0.9}}},
                {"purpose": "execution", "tier": "medium",
                 "supervision": {"router_feedback": {"is_correct": True, "confidence": 0.7}}},
            ]},
        }
        return {
            "status": "succeeded", "needs_review": False, "error": None,
            "final_answer": "The results are 200, 240, and 440.",
            "router_feedback": {
                "s1": {"confidence": 0.99, "is_correct": True},
                "s2": {"confidence": 0.95, "is_correct": False},
            },
            "node_results": node_results,
            "executions": [{"tier": "reviewer", "status": "succeeded"}],
            "execution_summary": {
                "reviewer_model_call_count": 1, "reviewer_model_success_count": 1,
                "combiner_model_call_count": 1 if kwargs.get("enable_combiner") else 0,
            },
        }

    def post_combiner(plan_arg, workflow_result, *, allow_partial=False):
        calls["post_combiner"] = {"allow_partial": allow_partial}
        return {"status": "succeeded", "answer": "The results are 200, 240, and 440."}

    deps = e2e.PipelineDependencies(
        decomposer_factory=lambda: decomposer,
        router_loader=lambda **kwargs: router,
        execute_workflow=execute_workflow,
        post_combiner=post_combiner,
        router_bandit_dir=REPO_ROOT / "router" / "data" / "bandit",
    )
    return deps, router, calls


def _args(tmp_path, mode="none", update_router=False):
    args = e2e.build_parser().parse_args([
        "--combiner-mode", mode, "--output-dir", str(tmp_path / "e2e"),
        "--skip-model-preflight",
    ])
    args.update_router = update_router
    return args


def test_runtime_import_paths_resolve_public_apis():
    e2e.configure_component_import_paths(REPO_ROOT)
    for module_name, symbol in [
        ("decomposer", "Decomposer"), ("router", "Router"),
        ("executor", "execute_workflow"), ("execution.config", "MODEL_BY_TIER"),
        ("combiner.client", "call_combiner_executor_workflow"),
        ("shared_context.shared_context", "SharedContext"),
    ]:
        assert hasattr(importlib.import_module(module_name), symbol)


@pytest.mark.parametrize(
    ("artifact_args", "feature_count"),
    [
        ([], 91),
        (["--router-bandit-dir", "router/data/bandit",
          "--router-features-dir", "router/data/features"], 67),
    ],
)
def test_e2e_routes_with_matching_artifacts(monkeypatch, artifact_args, feature_count):
    from router import featurizer

    monkeypatch.setattr(
        featurizer, "make_embedder",
        lambda *args, **kwargs: (lambda texts: np.zeros((len(texts), 384)), None),
    )
    args = e2e.build_parser().parse_args(artifact_args)
    router = e2e._load_dependencies(args).router_loader()
    decisions = router.route_plan(_plan())

    assert set(decisions) == {"s1", "s2", "s3"}
    assert all(decision.x.shape == (feature_count,) for decision in decisions.values())


def test_find_multi_parent_synthesis_nodes():
    assert [n["id"] for n in e2e.find_multi_parent_synthesis_nodes(_plan(True))] == ["s3"]


def test_router_rewards_skip_forced_and_combiner_feedback():
    decisions = {"s1": FakeDecision("s1", forced=True), "s2": FakeDecision("s2"), "s4": FakeDecision("s4")}
    feedback = {
        "s1": {"confidence": 0.99, "is_correct": True},
        "s2": {"confidence": 0.91, "is_correct": False},
        "s3": {"confidence": 0.88, "is_correct": True},
        "s4": {"confidence": None, "is_correct": True},
    }
    rewards, skipped = e2e.build_router_rewards(decisions, feedback, excluded_subtask_ids={"s3"})
    assert rewards == {"s2": 0.0, "s4": 1.0}
    assert skipped == {"s1": "forced_router_decision", "s3": "combiner_synthesis_not_router_tier"}


def test_required_model_tags_use_executor_module_layout():
    tags = e2e._required_model_tags("dag")
    assert "qwen2.5:14b" in tags
    assert "gemma4:12b" in tags


def test_run_pipeline_none_mode_with_fake_components(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPERVISOR_ENABLED", "true")
    deps, router, calls = _dependencies(False)
    report = e2e.run_pipeline(_args(tmp_path, "none"), dependencies=deps)
    assert report["status"] == "passed"
    assert report["checks"]["workflow_succeeded"] is True
    assert report["checks"]["expected_numbers"]["passed"] is True
    assert report["combiner"]["mode"] == "none"
    assert calls["execute_kwargs"]["enable_combiner"] is False
    assert [u["tier"] for u in report["router_feedback"]["updates"]] == ["small", "medium"]
    assert router.updated is None
    assert (Path(report["output_dir"]) / "report.json").is_file()


def test_run_pipeline_dag_mode_exercises_combiner(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPERVISOR_ENABLED", "true")
    deps, _, calls = _dependencies(True)
    report = e2e.run_pipeline(_args(tmp_path, "dag"), dependencies=deps)
    assert report["status"] == "passed"
    assert report["combiner"]["executed_node_ids"] == ["s3"]
    assert calls["execute_kwargs"]["enable_combiner"] is True


def test_run_pipeline_post_mode_calls_combiner(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPERVISOR_ENABLED", "true")
    deps, _, calls = _dependencies(False)
    args = _args(tmp_path, "post")
    args.allow_partial_combiner = True
    report = e2e.run_pipeline(args, dependencies=deps)
    assert report["status"] == "passed"
    assert report["combiner"]["status"] == "succeeded"
    assert calls["post_combiner"] == {"allow_partial": True}


def test_run_pipeline_saves_router_update_separately(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPERVISOR_ENABLED", "true")
    deps, router, _ = _dependencies(False)
    source_bandit = tmp_path / "source-bandit"
    source_bandit.mkdir()
    (source_bandit / "results.json").write_text(json.dumps({"baseline": True}))
    deps.router_bandit_dir = source_bandit
    report = e2e.run_pipeline(_args(tmp_path, "none", update_router=True), dependencies=deps)
    assert report["status"] == "passed"
    assert report["router_update"]["updated"] is True
    checkpoint_dir = Path(report["router_update"]["checkpoint_dir"])
    assert (checkpoint_dir / "linucb.npz").read_bytes() == b"fake-bandit-checkpoint"
    assert json.loads((checkpoint_dir / "results.json").read_text()) == {"baseline": True}
    assert report["router_update"]["baseline_overwritten"] is False
    assert [(u["sid"], u["tier"], u["reward"], u["source"]) for u in router.updated] == [
        ("s2", "small", 0.0, "assigned"), ("s2", "medium", 1.0, "escalated")]


def test_load_runtime_env_respects_existing_shell_override(tmp_path, monkeypatch):
    path = tmp_path / ".decomproute.env"
    path.write_text('export OLLAMA_HOST=127.0.0.1:11434\nexport COMBINER_MODEL="qwen3:4b-instruct"\n')
    monkeypatch.setenv("OLLAMA_HOST", "http://override:11434")
    monkeypatch.delenv("COMBINER_MODEL", raising=False)
    loaded = e2e.load_runtime_env(path)
    assert loaded == ["OLLAMA_HOST", "COMBINER_MODEL"]
    assert os.environ["OLLAMA_HOST"] == "http://override:11434"
    assert os.environ["COMBINER_MODEL"] == "qwen3:4b-instruct"
