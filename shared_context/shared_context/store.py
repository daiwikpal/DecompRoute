"""Shared Context: one JSON file per query that components read and write.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SharedContext:
    def __init__(self, data: dict, path: Path):
        self.data = data
        self.path = Path(path)

    # --- creating and loading ---------------------------------------------

    @classmethod
    def create(cls, plan, run_dir: str | Path = "runs", decomposition: dict | None = None) -> "SharedContext":
        """Start a context for one query from a decomposer Plan (or its JSON dict).

        `decomposition` is the planner's own cost record, e.g.
        {"prompt_tokens": ..., "completion_tokens": ..., "latency_s": ..., "repairs": [...]}.
        """
        if hasattr(plan, "model_dump"):
            plan = plan.model_dump(mode="json")
        query_id = uuid.uuid4().hex[:12]
        data = {
            "query_id": query_id,
            "query": plan["query"],
            "created_at": _now(),
            "plan": plan,
            "decomposition": decomposition or {},
            "routing": None,
            "execution": None,
        }
        ctx = cls(data, Path(run_dir) / f"{query_id}.json")
        ctx.save()
        return ctx

    @classmethod
    def from_decomposition(cls, result, run_dir: str | Path = "runs") -> "SharedContext":
        """Convenience wrapper for a decomposer.DecompositionResult."""
        return cls.create(
            result.plan,
            run_dir,
            decomposition={
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "latency_s": round(result.latency_s, 4),
                "repairs": result.repairs,
            },
        )

    @classmethod
    def load(cls, path: str | Path) -> "SharedContext":
        path = Path(path)
        return cls(json.loads(path.read_text(encoding="utf-8")), path)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        tmp.replace(self.path)  # never leave a half-written file behind

    def clear(self) -> None:
        """Delete this query's file once it is no longer needed."""
        self.path.unlink(missing_ok=True)

    # --- reading ----------------------------------------------------------

    @property
    def query_id(self) -> str:
        return self.data["query_id"]

    @property
    def plan(self) -> dict:
        """The decomposer Plan as a dict: the input to both the router and the executor."""
        return self.data["plan"]

    @property
    def terminal_id(self) -> str:
        return self.data["plan"]["terminal_id"]

    def subtask(self, subtask_id: str) -> dict:
        """The plan's node (description, contracts, impact) for this subtask."""
        for s in self.data["plan"]["subtasks"]:
            if s["id"] == subtask_id:
                return s
        raise KeyError(subtask_id)

    def tiers(self) -> dict[str, str]:
        """{subtask_id: tier} from the router: the executor's initial_tiers argument."""
        routing = self.data["routing"]
        if routing is None:
            raise RuntimeError("no routing recorded yet; call record_routing first")
        return {sid: d["tier"] for sid, d in routing["decisions"].items()}

    # --- writing ----------------------------------------------------------

    def record_routing(self, decisions: dict, router=None) -> None:
        """Store the router's tier decision for every subtask.

        `decisions` is Router.route_plan's {sid: Decision}, or router(plan)'s
        {sid: tier}. Pass the Router too to record its lam and force_large.
        Decision.x (the feature vector) is not stored; route_plan recomputes it.
        """
        decisions = {sid: _decision_dict(d) for sid, d in decisions.items()}
        plan_ids = {s["id"] for s in self.data["plan"]["subtasks"]}
        if set(decisions) != plan_ids:
            raise ValueError(f"decisions cover {sorted(decisions)}, but the plan has {sorted(plan_ids)}")
        self.data["routing"] = {
            "lam": getattr(router, "lam", None),
            "force_large": list(getattr(router, "force_large", ())),
            "decisions": decisions,
        }
        self.save()

    def record_execution(self, workflow_result: dict) -> None:
        """Store a summary of the executor's execute_workflow result.

        The full result (every attempt and model call) stays in the executor's
        own files; `files` points to them. Paths are None if the executor ran
        with output_dir=None.
        """
        if workflow_result["query"] != self.data["query"]:
            raise ValueError("workflow_result is for a different query")
        subtasks = {
            sid: {
                "status": r["status"],
                "initial_tier": r["assigned_tier"],
                "final_tier": r["final_attempt_tier"],
                "confidence": r["effective_confidence"],
                "confidence_source": r["effective_confidence_source"],
                "escalations": r["escalation"]["decisions"],
                "cross_check": r["cross_check"]["resolution"],
                "needs_review": r["escalation"]["needs_review"],
                "file": _abs_path(r.get("saved_to")),
            }
            for sid, r in workflow_result["node_results"].items()
        }
        summary_file = _abs_path(workflow_result.get("saved_to"))
        self.data["execution"] = {
            "run_id": workflow_result["run_id"],
            "status": workflow_result["status"],
            "final_answer": workflow_result["final_answer"],
            "needs_review": workflow_result["needs_review"],
            "stopped_at": workflow_result["stopped_at"],
            "error": workflow_result["error"],
            "outputs": workflow_result["outputs"],
            "subtasks": subtasks,
            "accounting": workflow_result["accounting"],
            "files": {
                "run_dir": str(Path(summary_file).parent) if summary_file else None,
                "summary": summary_file,
                "final_answer": _abs_path(workflow_result.get("final_answer_file")),
            },
        }
        self.save()


def _abs_path(path: str | None) -> str | None:
    # The executor reports paths relative to where it ran; make them usable from anywhere.
    return str(Path(path).resolve()) if path else None


def _decision_dict(decision) -> dict:
    if isinstance(decision, str):  # router(plan) returns bare tier names
        return {"tier": decision}
    if hasattr(decision, "to_dict"):  # router.Decision
        return decision.to_dict()
    return dict(decision)
