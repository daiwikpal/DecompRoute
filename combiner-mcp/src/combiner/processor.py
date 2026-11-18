"""Synthesis-only processing pipeline for completed subtask outputs."""

from collections.abc import Mapping
from typing import Any

from .errors import NoUsableSubtaskOutputsError
from .schemas import CombinedOutput, SubtaskOutput
from .synthesis import synthesize
from .validation import validate_output


def _metadata_task_ids(metadata: Mapping[str, Any] | None, *keys: str) -> list[str]:
    """Read task IDs from common Executor metadata list shapes."""
    if not metadata:
        return []
    found: list[str] = []
    for key in keys:
        value = metadata.get(key, [])
        if not isinstance(value, (list, tuple, set)):
            continue
        for item in value:
            if isinstance(item, Mapping):
                task_id = item.get("task_id", item.get("subtask_id", item.get("id")))
            else:
                task_id = item
            if task_id is not None and str(task_id).strip():
                normalized = str(task_id).strip()
                if normalized not in found:
                    found.append(normalized)
    return found


def _completeness_ids(
    outputs: list[SubtaskOutput],
    workflow_metadata: dict[str, Any] | None,
) -> tuple[list[str], list[str], list[str], int]:
    metadata = workflow_metadata or {}
    unexecuted = [item.task_id for item in outputs if item.status == "not_executed"]
    failed = [item.task_id for item in outputs if item.status == "failed"]
    partial = [item.task_id for item in outputs if item.status == "partial"]

    for task_id in _metadata_task_ids(
        metadata, "unexecuted_task_ids", "not_executed_task_ids",
        "missing_task_ids", "pending_task_ids", "pending_subtasks"
    ):
        if task_id not in unexecuted:
            unexecuted.append(task_id)
    for task_id in _metadata_task_ids(metadata, "failed_task_ids", "failed_subtasks"):
        if task_id not in failed:
            failed.append(task_id)
    for task_id in _metadata_task_ids(metadata, "partial_task_ids", "partial_subtasks"):
        if task_id not in partial:
            partial.append(task_id)

    # If the metadata lists all expected IDs, reconcile it against returned
    # records. This also protects the normalized-input tool from omissions.
    expected_ids = _metadata_task_ids(
        metadata, "expected_task_ids", "expected_subtask_ids", "expected_subtasks",
        "planned_subtasks",
    )
    returned_ids = {item.task_id for item in outputs}
    for task_id in expected_ids:
        if task_id not in returned_ids and task_id not in unexecuted:
            unexecuted.append(task_id)

    expected_count = metadata.get("expected_subtasks", metadata.get("expected_node_count"))
    if isinstance(expected_count, (list, tuple, set)):
        expected_count = len(expected_count)
    if isinstance(expected_count, bool) or not isinstance(expected_count, int):
        expected_count = len(expected_ids) if expected_ids else None
    if expected_count is not None and expected_count >= 0:
        accounted_ids = returned_ids | set(unexecuted) | set(failed) | set(partial)
        unidentified_unexecuted_count = max(0, expected_count - len(accounted_ids))
    else:
        unidentified_unexecuted_count = 0

    return unexecuted, failed, partial, unidentified_unexecuted_count


def _build_unresolved_issues(
    outputs: list[SubtaskOutput],
    unexecuted_task_ids: list[str],
    failed_task_ids: list[str],
    partial_task_ids: list[str],
    unidentified_unexecuted_count: int,
) -> list[str]:
    issues: list[str] = []
    for item in outputs:
        if item.status == "partial":
            issues.append(f"Task {item.task_id} returned a partial result.")
        elif item.status == "failed":
            issues.append(f"Task {item.task_id} failed.")
        elif item.status == "not_executed":
            issues.append(f"Task {item.task_id} was not executed; no result is available.")

    for task_id in partial_task_ids:
        issue = f"Task {task_id} is marked partial in workflow metadata."
        if issue not in issues and not any(
            f"Task {task_id} " in existing and "partial" in existing for existing in issues
        ):
            issues.append(issue)
    for task_id in failed_task_ids:
        issue = f"Task {task_id} is marked failed in workflow metadata."
        if issue not in issues and not any(
            f"Task {task_id} " in existing and "failed" in existing for existing in issues
        ):
            issues.append(issue)
    for task_id in unexecuted_task_ids:
        issue = f"Task {task_id} was not executed; no result is available."
        if issue not in issues:
            issues.append(issue)
    if unidentified_unexecuted_count:
        issues.append(
            f"Workflow metadata indicates {unidentified_unexecuted_count} additional "
            "unexecuted task(s), but their task IDs were not supplied."
        )
    return issues


def prepare_subtask_outputs(
    outputs: list[SubtaskOutput],
    workflow_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize outputs and make incomplete workflow states explicit."""

    if not outputs:
        raise ValueError("At least one subtask output is required.")

    task_ids = [item.task_id for item in outputs]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Duplicate subtask IDs detected.")

    (
        unexecuted_task_ids,
        failed_task_ids,
        partial_task_ids,
        unidentified_unexecuted_count,
    ) = _completeness_ids(outputs, workflow_metadata)
    unresolved_issues = _build_unresolved_issues(
        outputs,
        unexecuted_task_ids,
        failed_task_ids,
        partial_task_ids,
        unidentified_unexecuted_count,
    )

    prepared: dict[str, Any] = {
        "subtask_outputs": [item.model_dump(mode="json") for item in outputs],
        "unresolved_issues": unresolved_issues,
        "unexecuted_task_ids": unexecuted_task_ids,
        "failed_task_ids": failed_task_ids,
        "partial_task_ids": partial_task_ids,
        "unidentified_unexecuted_count": unidentified_unexecuted_count,
    }
    if workflow_metadata:
        prepared["workflow_metadata"] = workflow_metadata
    return prepared


def _confidence_ceiling(
    workflow_metadata: dict[str, Any] | None,
    unexecuted_task_ids: list[str],
    failed_task_ids: list[str],
    partial_task_ids: list[str],
    unidentified_unexecuted_count: int,
) -> tuple[float, str] | None:
    """Return a deterministic upper bound based on workflow completeness.

    The LLM still assesses consistency. This rule prevents its score from
    ignoring known incomplete execution states; it is a heuristic ceiling,
    not a probability calibration.
    """
    critical_ids = list(dict.fromkeys([*failed_task_ids, *unexecuted_task_ids]))
    partial_count = len(set(partial_task_ids))
    critical_count = len(critical_ids) + unidentified_unexecuted_count
    cap = 1.0
    reasons: list[str] = []

    if partial_count:
        partial_cap = max(0.55, 0.84 - 0.05 * (partial_count - 1))
        cap = min(cap, partial_cap)
        reasons.append(f"{partial_count} partial task(s)")

    if critical_count:
        critical_cap = max(0.30, 0.64 - 0.05 * (critical_count - 1))
        cap = min(cap, critical_cap)
        reasons.append(
            f"{len(set(failed_task_ids))} failed, "
            f"{len(set(unexecuted_task_ids))} identified unexecuted, and "
            f"{unidentified_unexecuted_count} unidentified unexecuted task(s)"
        )

    raw_status = (workflow_metadata or {}).get("status", "")
    status = str(getattr(raw_status, "value", raw_status)).strip().lower()
    if status in {"failed", "cancelled", "canceled", "incomplete", "stopped"}:
        cap = min(cap, 0.69)
        reasons.append(f"workflow status '{status}'")
    elif status == "partial" and not partial_count and not critical_count:
        cap = min(cap, 0.69)
        reasons.append("workflow status 'partial' without task-level completion details")

    if not reasons:
        return None
    return cap, ", ".join(reasons)


def combine_outputs(
    question: str,
    outputs: list[SubtaskOutput],
    workflow_metadata: dict[str, Any] | None = None,
    *,
    output_type: str | None = None,
    result_schema: dict[str, Any] | None = None,
) -> CombinedOutput:
    """Combine available outputs and report the full completion state.

    This main path does not rerun subtasks or invoke optional verification
    functions. It synthesizes existing Executor outputs only.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("The original question cannot be empty.")
        
    supported_output_types = {
        "number",
        "text",
        "list",
        "boolean",
        "code",
        "label",
    }

    if (
        output_type is not None
        and output_type not in supported_output_types
    ):
        raise ValueError(
            f"Unsupported Combiner output_type: {output_type!r}"
        )

    if not outputs or all(item.status == "not_executed" for item in outputs):
        metadata_unexecuted = _metadata_task_ids(
            workflow_metadata,
            "unexecuted_task_ids", "not_executed_task_ids", "missing_task_ids",
            "pending_task_ids", "pending_subtasks",
        )
        unexecuted_ids = list(dict.fromkeys([
            *[item.task_id for item in outputs], *metadata_unexecuted
        ]))
        raise NoUsableSubtaskOutputsError(unexecuted_ids)

    prepared = prepare_subtask_outputs(outputs, workflow_metadata)
    synthesis_kwargs: dict[str, Any] = {
        "question": question,
        "prepared_outputs": prepared,
        "output_type": output_type,
    }
    
    if result_schema is not None:
        synthesis_kwargs["result_schema"] = result_schema
    
    synthesis_result = synthesize(**synthesis_kwargs)

    unexecuted_task_ids = prepared["unexecuted_task_ids"]
    failed_task_ids = prepared["failed_task_ids"]
    partial_task_ids = prepared["partial_task_ids"]
    unidentified_unexecuted_count = prepared["unidentified_unexecuted_count"]
    original_confidence = synthesis_result["combination_confidence"]
    confidence = original_confidence
    confidence_reason = synthesis_result["confidence_reason"]
    ceiling = _confidence_ceiling(
        workflow_metadata,
        unexecuted_task_ids,
        failed_task_ids,
        partial_task_ids,
        unidentified_unexecuted_count,
    )
    if ceiling is not None:
        cap, completeness_reason = ceiling
        confidence = min(original_confidence, cap)
        if confidence < original_confidence:
            adjustment = (
                f" Deterministic completeness ceiling applied: the model proposed "
                f"{original_confidence:.2f}, capped at {cap:.2f} because of "
                f"{completeness_reason}. This is a heuristic ceiling, not a "
                f"calibrated probability."
            )
        else:
            adjustment = (
                f" Completeness check: {completeness_reason}; the model score "
                f"({original_confidence:.2f}) was already at or below the "
                f"{cap:.2f} heuristic ceiling. This is not a calibrated probability."
            )
        confidence_reason = confidence_reason.rstrip() + adjustment

    enriched_metadata = dict(workflow_metadata or {})
    if unexecuted_task_ids:
        enriched_metadata["unexecuted_task_ids"] = unexecuted_task_ids
    if failed_task_ids:
        enriched_metadata["failed_task_ids"] = failed_task_ids
    if partial_task_ids:
        enriched_metadata["partial_task_ids"] = partial_task_ids
    if unidentified_unexecuted_count:
        enriched_metadata["unidentified_unexecuted_count"] = unidentified_unexecuted_count

    source_task_ids = [item.task_id for item in outputs if item.status != "not_executed"]   
    result = CombinedOutput(
        answer=synthesis_result["answer"],
        result_value=synthesis_result.get("result_value"),
        result_type=synthesis_result.get("result_type"),
        source_task_ids=source_task_ids,
        combination_confidence=confidence,
        confidence_reason=confidence_reason,
        executions=synthesis_result["executions"],
        workflow_metadata=enriched_metadata,
        unexecuted_task_ids=unexecuted_task_ids,
        failed_task_ids=failed_task_ids,
        partial_task_ids=partial_task_ids,
        unidentified_unexecuted_count=unidentified_unexecuted_count,
        unresolved_issues=prepared["unresolved_issues"],
    )
    result.validation_errors = validate_output(result, outputs)
    return result
