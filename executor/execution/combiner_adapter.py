"""Adapt workflow synthesis requests and combiner responses for executor integration."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from combiner.client import call_combiner_subtask_outputs


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


def _normalize_parent_result(
    parent_id: str,
    record: Mapping[str, Any],
) -> dict[str, Any]:
    """Normalize one direct parent's Executor result."""

    subtask = record.get("subtask") or {}
    escalation = record.get("escalation") or {}

    raw_status = str(
        _enum_value(record.get("status", "failed"))
    ).strip().lower()

    needs_review = bool(
        record.get("needs_review")
        or escalation.get("needs_review")
        or record.get("accepted") is False
    )

    if raw_status in {"succeeded", "success", "completed"}:
        status = (
            "partial"
            if needs_review or record.get("result") is None
            else "success"
        )
    elif raw_status in {"partial", "needs_review", "incomplete"}:
        status = "partial"
    elif raw_status in {
        "not_executed",
        "pending",
        "skipped",
        "blocked",
        "cancelled",
        "canceled",
    }:
        status = "not_executed"
    else:
        status = "failed"

    return {
        "task_id": parent_id,
        "task_type": str(
            _enum_value(subtask.get("task_type", "reasoning"))
        ),
        "description": subtask.get("description", ""),
        "output_name": subtask.get("output_name"),
        "output_type": _enum_value(subtask.get("output_type")),
        "status": status,
        "output": record.get("result"),
        "depends_on": list(subtask.get("depends_on") or []),

        # Keep confidence semantics explicit in metadata.
        "confidence": None,
        "evidence": [],
        "is_terminal": bool(subtask.get("is_terminal", False)),
        "metadata": {
            "executor_status": raw_status,
            "accepted": record.get("accepted"),
            "needs_review": needs_review,
            "review_reasons": list(
                record.get("review_reasons") or []
            ),
            "candidate_confidence": record.get(
                "candidate_confidence",
                record.get("confidence"),
            ),
            "confidence_source": record.get(
                "effective_confidence_source"
            ),
            "supervisor_verdict": record.get(
                "supervisor_verdict"
            ),
            "supervisor_confidence": record.get(
                "supervisor_confidence"
            ),
            "assigned_tier": record.get("assigned_tier"),
            "final_attempt_tier": record.get(
                "final_attempt_tier"
            ),
            "cross_check": record.get("cross_check") or {},
        },
    }


async def generate_combiner_candidate(
    *,
    node: dict[str, Any],
    parent_results: Mapping[str, Mapping[str, Any]],
    original_query: str,
    request_id: str,
) -> dict[str, Any]:
    """Generate one typed candidate; acceptance is decided separately."""

    dependencies = list(node.get("depends_on") or [])

    if len(dependencies) < 2:
        raise ValueError(
            "Combiner execution requires at least two direct parents."
        )

    if _enum_value(node.get("task_type")) != "synthesis":
        raise ValueError(
            "Combiner execution is restricted to synthesis nodes."
        )

    missing = [
        parent_id
        for parent_id in dependencies
        if parent_id not in parent_results
    ]
    if missing:
        raise ValueError(
            f"Missing parent results for Combiner node: {missing}"
        )

    normalized_parents = [
        _normalize_parent_result(
            parent_id,
            parent_results[parent_id],
        )
        for parent_id in dependencies
    ]

    parent_review_ids = [
        item["task_id"]
        for item in normalized_parents
        if item["metadata"]["needs_review"]
    ]

    parent_confidences = [
        {
            "task_id": item["task_id"],
            "candidate_confidence": item["metadata"][
                "candidate_confidence"
            ],
            "confidence_source": item["metadata"][
                "confidence_source"
            ],
            "supervisor_confidence": item["metadata"][
                "supervisor_confidence"
            ],
            "supervisor_verdict": item["metadata"][
                "supervisor_verdict"
            ],
            "accepted": item["metadata"]["accepted"],
            "needs_review": item["metadata"]["needs_review"],
        }
        for item in normalized_parents
    ]

    combiner_kwargs: dict[str, Any] = {}

    if node.get("result_schema") is not None:
        combiner_kwargs["result_schema"] = node["result_schema"]
    
    combined = await call_combiner_subtask_outputs(
        user_question=node["description"],
        subtask_outputs=normalized_parents,
        output_type=_enum_value(node["output_type"]),
        workflow_metadata={
            "scope": "direct_parent_synthesis",
            "original_query": original_query,
            "target_node_id": node["id"],
            "target_request_id": request_id,
            "expected_task_ids": dependencies,
            "expected_node_count": len(dependencies),
            "parent_review_task_ids": parent_review_ids,
        },
        **combiner_kwargs,
    )

    if not isinstance(combined, dict):
        raise RuntimeError(
            "Combiner returned a non-object response."
        )

    executions = combined.get("executions")
    if not isinstance(executions, list) or any(
        not isinstance(record, dict)
        for record in executions
    ):
        raise RuntimeError(
            "Combiner response has invalid execution accounting."
        )

    execution_logs = [
        {
            **record,
            "node_id": node["id"],
            "candidate_request_id": request_id,
        }
        for record in executions
    ]

    succeeded = combined.get("status") == "succeeded"

    if succeeded:
        if (
            combined.get("result_type")
            != _enum_value(node["output_type"])
            or "result_value" not in combined
            or combined["result_value"] is None
        ):
            raise RuntimeError(
                "Combiner response does not satisfy the typed result contract."
            )

        if not execution_logs:
            raise RuntimeError(
                "Successful Combiner synthesis has no execution record."
            )

    return {
        "node_id": node["id"],
        "subtask": node,
        "request_id": request_id,
        "execution_route": "combiner",
        "status": "succeeded" if succeeded else "failed",
        "result": combined.get("result_value") if succeeded else None,

        # Do not substitute combination confidence for correctness confidence.
        "confidence": None,
        "candidate_confidence": None,
        "effective_confidence": None,
        "effective_confidence_source": "unknown",
        "parent_confidences": parent_confidences,
        "combination_confidence": combined.get(
            "combination_confidence"
        ),
        "combination_confidence_reason": combined.get(
            "confidence_reason"
        ),

        "executions": execution_logs,
        "parent_review_task_ids": parent_review_ids,
        "combiner": combined,
        "error": (
            None
            if succeeded
            else combined.get("error")
            or "Combiner did not produce a successful result."
        ),
    }