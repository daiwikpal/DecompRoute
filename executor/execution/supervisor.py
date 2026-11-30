"""Supervisor interface, deterministic checks, and semantic reviewer routing."""

from __future__ import annotations

import math
import time
from typing import Any

from .config import SUPERVISOR_ENABLED, SUPERVISOR_MODEL
from .reviewer import OllamaReviewer


VALID_VERDICTS = {"pass", "fail", "uncertain", None}
VALID_REVIEW_STATUSES = {"completed", "not_configured", "skipped", "error"}


def _router_feedback(
    review_status: str,
    verdict: str | None,
    confidence: float | None,
) -> dict[str, Any] | None:
    """Return a two-field Router signal only for conclusive completed reviews."""
    if review_status != "completed" or verdict not in {"pass", "fail"}:
        return None
    return {
        "confidence": confidence,
        "is_correct": verdict == "pass",
    }


class LLMReviewerPlaceholder:
    """Explicit no-op reviewer for tests or runs that intentionally disable semantics."""

    model_name = SUPERVISOR_MODEL

    def review(self, context: dict[str, Any]) -> dict[str, Any]:
        return {
            "review_status": "not_configured",
            "verdict": None,
            "confidence": None,
            "reason": "Semantic reviewer is not configured; no correctness verdict was produced.",
            "issues": [],
            "reviewer_model": self.model_name,
        }


def build_review_context(
    *,
    node: dict,
    parent_outputs: dict,
    result: dict,
    tier: str,
    request_id: str,
) -> dict[str, Any]:
    """Build a compact, explicit context for deterministic and semantic review."""
    return {
        "request_id": request_id,
        "tier": tier,
        "task": {
            "id": node.get("id"),
            "description": node.get("description"),
            "task_type": node.get("task_type"),
            "output_type": node.get("output_type"),
            "impact_level": node.get("impact_level"),
            "depends_on": list(node.get("depends_on", [])),
            "inputs": node.get("inputs", []),
            "is_bottleneck": bool(node.get("is_bottleneck", False)),
            "dependency_impact": node.get("dependency_impact"),
        },
        "parent_outputs": dict(parent_outputs),
        "candidate": {
            "status": result.get("status"),
            "result": result.get("result"),
            "confidence": result.get("confidence"),
            "selected_model_tier": result.get("selected_model_tier"),
        },
    }


def _matches_output_type(value: Any, output_type: str) -> bool:
    if value is None:
        return False
    if output_type == "number":
        return type(value) is int or (type(value) is float and math.isfinite(value))
    if output_type in {"text", "label", "code"}:
        return isinstance(value, str)
    if output_type == "list":
        return isinstance(value, list)
    if output_type == "boolean":
        return type(value) is bool
    return False


def eligibility_gate(context: dict[str, Any]) -> dict[str, Any]:
    """Reject ineligible review inputs before any reviewer is called."""
    candidate = context["candidate"]
    task = context["task"]
    if candidate.get("status") != "succeeded":
        return {"eligible": False, "reason": "Candidate execution did not succeed."}
    if task.get("output_type") not in {"number", "text", "label", "code", "list", "boolean"}:
        return {"eligible": False, "reason": "Unsupported or missing output contract."}
    return {"eligible": True, "reason": None}


def run_deterministic_checks(context: dict[str, Any]) -> dict[str, Any]:
    """Validate result shape and confidence without claiming semantic correctness."""
    candidate = context["candidate"]
    task = context["task"]
    result_value = candidate.get("result")
    output_type = task.get("output_type")
    confidence = candidate.get("confidence")

    checks = {
        "execution_succeeded": candidate.get("status") == "succeeded",
        "output_type_matches": _matches_output_type(result_value, output_type),
        "confidence_valid": (
            confidence is None
            or (
                type(confidence) in (int, float)
                and math.isfinite(float(confidence))
                and 0.0 <= float(confidence) <= 1.0
            )
        ),
        "declared_dependencies_available": all(
            dep in context["parent_outputs"]
            for dep in task.get("depends_on", [])
        ),
    }
    issues = [name for name, passed in checks.items() if not passed]
    return {
        "checks": checks,
        "issues": issues,
        "passed": not issues,
    }


def _normalize_reviewer_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Accept the new verdict envelope and the previous passed/confidence shape."""
    if not isinstance(payload, dict):
        raise TypeError("Reviewer must return a dictionary.")

    verdict = payload.get("verdict")
    if "verdict" not in payload and "passed" in payload:
        passed = payload.get("passed")
        if passed is not None and type(passed) is not bool:
            raise ValueError("Reviewer passed must be True, False, or None.")
        if passed is True:
            verdict = "pass"
        elif passed is False:
            verdict = "fail"
        else:
            verdict = "uncertain"

    if verdict not in VALID_VERDICTS:
        raise ValueError("Reviewer verdict must be pass, fail, uncertain, or None.")

    confidence = payload.get("confidence")
    if confidence is not None:
        if type(confidence) not in (int, float) or not math.isfinite(float(confidence)):
            raise ValueError("Reviewer confidence must be a finite number or None.")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("Reviewer confidence must be between 0 and 1.")
        confidence = float(confidence)

    status = payload.get("review_status", "completed")
    if status not in VALID_REVIEW_STATUSES:
        raise ValueError(f"Unsupported review_status: {status!r}.")
        
    allowed_verdicts = {
        "completed": {"pass", "fail", "uncertain"},
        "error": {"uncertain"},
        "skipped": {None},
        "not_configured": {None},
    }
    
    if verdict not in allowed_verdicts[status]:
        raise ValueError(
            f"Inconsistent review_status/verdict: {status!r}/{verdict!r}."
        )

    issues = payload.get("issues", [])
    if not isinstance(issues, list):
        raise ValueError("Reviewer issues must be a list.")

    return {
        "review_status": status,
        "verdict": verdict,
        "passed": True if verdict == "pass" else False if verdict == "fail" else None,
        "confidence": confidence,
        "reason": payload.get("reason"),
        "checks": payload.get("checks", {}),
        "issues": issues,
        "reviewer_model": payload.get("reviewer_model"),
        "review_latency_s": payload.get("review_latency_s", 0.0),
        "request_id": payload.get("request_id"),
        "executions": payload.get("executions", []),
        "router_feedback": _router_feedback(status, verdict, confidence),
    }


class Supervisor:
    """Run deterministic checks and delegate semantic review when configured."""

    def __init__(
        self,
        reviewer: Any | None = None,
        *,
        enabled: bool = SUPERVISOR_ENABLED,
    ) -> None:
        self.enabled = enabled
        self.reviewer = reviewer
        if self.enabled and self.reviewer is None:
            self.reviewer = OllamaReviewer()

    def review(
        self,
        *,
        node: dict,
        parent_outputs: dict,
        result: dict,
        tier: str,
        request_id: str,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        context = build_review_context(
            node=node,
            parent_outputs=parent_outputs,
            result=result,
            tier=tier,
            request_id=request_id,
        )

        if not self.enabled:
            return {
                "review_status": "skipped",
                "verdict": None,
                "confidence": None,
                "reason": "Supervisor is disabled by configuration.",
                "checks": {},
                "issues": [],
                "reviewer_model": None,
                "router_feedback": None,
                "review_latency_s": time.perf_counter() - started,
                "request_id": request_id,
                "executions": [],
            }

        eligibility = eligibility_gate(context)
        if not eligibility["eligible"]:
            return {
                "review_status": "skipped",
                "verdict": None,
                "confidence": None,
                "reason": eligibility["reason"],
                "checks": {},
                "issues": [eligibility["reason"]],
                "reviewer_model": None,
                "router_feedback": None,
                "review_latency_s": time.perf_counter() - started,
                "request_id": request_id,
                "executions": [],
            }

        deterministic = run_deterministic_checks(context)
        if not deterministic["passed"]:
            return {
                "review_status": "completed",
                "verdict": "fail",
                "confidence": None,
                "reason": "Candidate failed one or more deterministic output-contract checks.",
                "checks": deterministic["checks"],
                "issues": deterministic["issues"],
                "reviewer_model": None,
                "router_feedback": {
                    "confidence": None,
                    "is_correct": False,
                },
                "review_latency_s": time.perf_counter() - started,
                "request_id": request_id,
                "executions": [],
            }

        try:
            if hasattr(self.reviewer, "review"):
                reviewer_payload = self.reviewer.review(context)
            elif callable(self.reviewer):
                reviewer_payload = self.reviewer(context)
            else:
                raise TypeError("Configured reviewer must be callable or expose review().")
            normalized = _normalize_reviewer_payload(reviewer_payload)
        except Exception as exc:
            normalized = {
                "review_status": "error",
                "verdict": "uncertain",
                "confidence": None,
                "reason": f"Reviewer error: {type(exc).__name__}: {exc}",
                "checks": {},
                "issues": ["semantic_reviewer_error"],
                "reviewer_model": getattr(self.reviewer, "model_name", None),
                "router_feedback": None,
                "executions": [],
            }

        normalized["checks"] = {
            **deterministic["checks"],
            **(normalized.get("checks") or {}),
        }
        normalized["issues"] = [*deterministic["issues"], *normalized.get("issues", [])]
        normalized["review_latency_s"] = (
            time.perf_counter() - started
            if normalized.get("review_latency_s") in (None, 0.0)
            else normalized["review_latency_s"]
        )
        normalized["request_id"] = normalized.get("request_id") or request_id
        normalized.setdefault("executions", [])
        return normalized


def normalize_supervision_result(
    payload: dict[str, Any],
    *,
    request_id: str,
) -> dict[str, Any]:
    """Normalize callbacks and class-based supervisors to one stable schema."""
    normalized = _normalize_reviewer_payload(payload)
    normalized["request_id"] = normalized.get("request_id") or request_id
    normalized.setdefault("checks", {})
    normalized.setdefault("issues", [])
    normalized.setdefault("executions", [])
    normalized.setdefault("review_latency_s", 0.0)
    return normalized
