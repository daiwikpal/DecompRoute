"""Convert the existing Decomposer + Executor result contract for the Combiner."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from combiner.errors import IncompleteWorkflowError


def _as_mapping(value: Any, label: str) -> dict[str, Any]:
    """Accept a mapping or a Pydantic model with ``model_dump``."""
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping or Pydantic model.")
    return dict(value)


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


def _executor_status(value: Any) -> str:
    normalized = str(value or "failed").strip().lower()
    if normalized in {"succeeded", "success", "completed", "complete"}:
        return "success"
    if normalized in {"partial", "needs_review", "incomplete"}:
        return "partial"
    if normalized in {
        "not_executed", "unexecuted", "not_started", "pending", "skipped",
        "cancelled", "canceled", "blocked", "not_run", "queued", "waiting",
        "deferred",
    }:
        return "not_executed"
    return "failed"


def _safe_executor_metadata(record: Mapping[str, Any]) -> dict[str, Any]:
    """Keep useful execution provenance without duplicating raw model logs."""
    escalation = record.get("escalation") or {}
    if not isinstance(escalation, Mapping):
        escalation = {}
    cross_check = record.get("cross_check") or {}
    if not isinstance(cross_check, Mapping):
        cross_check = {}

    metadata = {
        "assigned_tier": record.get("assigned_tier"),
        "selected_model_tier": record.get("selected_model_tier"),
        "final_attempt_tier": record.get("final_attempt_tier"),
        "effective_confidence_source": record.get("effective_confidence_source"),
        "request_id": record.get("request_id"),
        "needs_review": (escalation.get("needs_review")
                         if escalation else None),
        "escalation": {
            key: escalation.get(key)
            for key in (
                "attempt_count", "fallback_used", "fallback_reason",
                "decisions", "accepted_with_low_confidence", "needs_review",
            )
            if key in escalation
        },
        "cross_check": dict(cross_check),
        "accounting": dict(record.get("accounting") or {}),
    }
    return {key: value for key, value in metadata.items() if value is not None}


def adapt_executor_workflow(
    decomposition: Any,
    workflow_result: Mapping[str, Any],
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Build the native Combiner MCP payload from Decomposer/Executor objects.

    Actual Executor contract consumed here:
      * workflow_result['status'], ['query'], ['terminal_id'],
        ['execution_order'], ['node_results'], ['outputs'], ['accounting']
      * each node_results[sid] contains ['status'], ['result'], ['confidence'],
        ['effective_confidence'] (when present), and ['subtask'].

    The adapter preserves native Decomposer task types and does not fabricate
    evidence. Executor confidence is carried as provenance, not treated as
    proof that an output is correct.
    """

    # DecompositionResult from planner exposes ``plan``; Plan is Pydantic.
    if hasattr(decomposition, "plan") and not hasattr(decomposition, "subtasks"):
        decomposition = decomposition.plan
    plan = _as_mapping(decomposition, "decomposition")
    if "plan" in plan and "subtasks" not in plan:
        plan = _as_mapping(plan["plan"], "decomposition.plan")

    workflow = _as_mapping(workflow_result, "workflow_result")
    query = plan.get("query") or workflow.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("The decomposition or workflow result must contain a query.")
    workflow_query = workflow.get("query")
    if workflow_query and workflow_query != query:
        raise ValueError("Decomposition query and Executor workflow query do not match.")

    workflow_status = str(_enum_value(workflow.get("status") or "unknown")).strip().lower()

    subtasks = plan.get("subtasks")
    raw_node_results = workflow.get("node_results")
    if raw_node_results is None:
        raw_node_results = {}
    if not isinstance(subtasks, list) or not subtasks:
        raise ValueError("Decomposition must contain a non-empty 'subtasks' list.")
    if not isinstance(raw_node_results, Mapping):
        raise TypeError("Executor workflow 'node_results' must be a mapping.")

    # Normalize result keys once. Executor IDs are strings in the public
    # contract, but accepting enum/int-like keys here avoids a fragile lookup
    # mismatch after IDs are stringified for the normalized payload.
    node_results: dict[str, Any] = {}
    for raw_sid, record in raw_node_results.items():
        sid = str(raw_sid)
        if sid in node_results:
            raise ValueError(f"Duplicate Executor node result id after normalization: {sid}")
        node_results[sid] = record

    nodes_by_id: dict[str, dict[str, Any]] = {}
    for node in subtasks:
        node_dict = _as_mapping(node, "decomposition subtask")
        sid = str(node_dict.get("id", "")).strip()
        if not sid:
            raise ValueError("Every decomposition subtask must have an id.")
        if sid in nodes_by_id:
            raise ValueError(f"Duplicate decomposition subtask id: {sid}")
        nodes_by_id[sid] = node_dict

    raw_order = workflow.get("execution_order")
    if isinstance(raw_order, list):
        order = list(dict.fromkeys(
            str(sid) for sid in raw_order if str(sid) in node_results
        ))
    else:
        order = list(node_results)
    # Preserve any returned node omitted from execution_order.
    order.extend(sid for sid in node_results if sid not in order)

    normalized_outputs: list[dict[str, Any]] = []
    for sid in order:
        record = _as_mapping(node_results[sid], f"node_results[{sid}]")
        node = nodes_by_id.get(sid)
        if node is None:
            nested_node = record.get("subtask")
            if nested_node is None:
                raise ValueError(f"Executor result {sid!r} has no matching decomposition node.")
            node = _as_mapping(nested_node, f"node_results[{sid}].subtask")

        raw_status = record.get("status", "failed")
        normalized_status = _executor_status(_enum_value(raw_status))
        raw_confidence = record.get("effective_confidence")
        if raw_confidence is None:
            raw_confidence = record.get("confidence")

        output = record.get("result")
        # Do not claim an execution succeeded when the Executor returned no result.
        if normalized_status == "success" and output is None:
            normalized_status = "partial"

        evidence = record.get("evidence", [])
        if not isinstance(evidence, list) or not all(isinstance(x, str) for x in evidence):
            evidence = []

        execution_subtask = record.get("subtask")
        if isinstance(execution_subtask, Mapping):
            resolved_inputs = execution_subtask.get("inputs", node.get("inputs", []))
        else:
            resolved_inputs = node.get("inputs", [])

        dependencies = node.get("depends_on") or []
        normalized_outputs.append({
            "task_id": sid,
            "task_type": str(_enum_value(node.get("task_type", "other"))),
            "description": str(node.get("description", "")),
            "output_name": node.get("output_name"),
            "output_type": str(_enum_value(node.get("output_type")))
                if node.get("output_type") is not None else None,
            "status": normalized_status,
            "output": output,
            "depends_on": [str(dep) for dep in dependencies],
            "confidence": raw_confidence,
            "evidence": evidence,
            "is_terminal": bool(node.get("is_terminal", sid == workflow.get("terminal_id"))),
            "metadata": {
                "impact_level": str(_enum_value(node.get("impact_level")))
                    if node.get("impact_level") is not None else None,
                "complexity": node.get("complexity"),
                "inputs": node.get("inputs", []),
                "resolved_inputs": resolved_inputs,
                "executor": _safe_executor_metadata(record),
                "executor_status": _enum_value(raw_status),
            },
        })

    # A decomposition task omitted from node_results is not silently dropped.
    # Represent it as not_executed with a null output: this records the missing
    # work without fabricating an Executor result or claiming it failed.
    for sid, node in nodes_by_id.items():
        if sid in node_results:
            continue
        normalized_outputs.append({
            "task_id": sid,
            "task_type": str(_enum_value(node.get("task_type", "other"))),
            "description": str(node.get("description", "")),
            "output_name": node.get("output_name"),
            "output_type": str(_enum_value(node.get("output_type")))
                if node.get("output_type") is not None else None,
            "status": "not_executed",
            "output": None,
            "depends_on": [str(dep) for dep in (node.get("depends_on") or [])],
            "confidence": None,
            "evidence": [],
            "is_terminal": bool(node.get("is_terminal", sid == workflow.get("terminal_id"))),
            "metadata": {
                "impact_level": str(_enum_value(node.get("impact_level")))
                    if node.get("impact_level") is not None else None,
                "complexity": node.get("complexity"),
                "inputs": node.get("inputs", []),
                "resolved_inputs": node.get("inputs", []),
                "executor": {},
                "executor_status": "not_returned_by_executor",
                "not_executed_reason": (
                    "No node_results entry was returned for this decomposition task."
                ),
            },
        })

    if not normalized_outputs:
        raise ValueError("Decomposition contains no tasks to normalize.")

    unexecuted_task_ids = [
        item["task_id"] for item in normalized_outputs
        if item["status"] == "not_executed"
    ]
    failed_task_ids = [
        item["task_id"] for item in normalized_outputs
        if item["status"] == "failed"
    ]
    partial_task_ids = [
        item["task_id"] for item in normalized_outputs
        if item["status"] == "partial"
    ]
    planned_task_ids = list(nodes_by_id)
    unexpected_task_ids = [sid for sid in order if sid not in nodes_by_id]
    incomplete_task_ids = [
        item["task_id"] for item in normalized_outputs
        if item["status"] != "success" and item["task_id"] in nodes_by_id
    ]
    if (workflow_status != "succeeded" or incomplete_task_ids) and not allow_partial:
        raise IncompleteWorkflowError(workflow_status, incomplete_task_ids)

    workflow_metadata = {
        key: workflow.get(key)
        for key in (
            "run_id", "status", "terminal_id", "needs_review", "stopped_at",
            "error", "execution_order", "initial_tiers", "accounting", "final_answer",
        )
        if key in workflow
    }
    workflow_metadata["status"] = workflow_status
    workflow_metadata["allow_partial"] = allow_partial
    workflow_metadata["expected_task_ids"] = planned_task_ids
    workflow_metadata["returned_task_ids"] = list(node_results)
    workflow_metadata["unexecuted_task_ids"] = unexecuted_task_ids
    workflow_metadata["failed_task_ids"] = failed_task_ids
    workflow_metadata["partial_task_ids"] = partial_task_ids
    workflow_metadata["unexpected_task_ids"] = unexpected_task_ids
    workflow_metadata["expected_node_count"] = len(planned_task_ids)
    workflow_metadata["combined_node_count"] = sum(
        item["status"] != "not_executed" for item in normalized_outputs
    )
    workflow_metadata["normalized_task_count"] = len(normalized_outputs)
    workflow_metadata["execution_completeness_mismatch"] = bool(
        workflow_status == "succeeded" and incomplete_task_ids
    )
    workflow_metadata["unexecuted_node_count"] = len(unexecuted_task_ids)
    workflow_metadata["failed_node_count"] = len(failed_task_ids)
    workflow_metadata["partial_node_count"] = len(partial_task_ids)

    return {
        "user_question": query,
        "subtask_outputs": normalized_outputs,
        "workflow_metadata": workflow_metadata,
    }
