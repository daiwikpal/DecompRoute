"""Structural checks for the final Combiner response (not task verification)."""

from .schemas import CombinedOutput, SubtaskOutput


def validate_output(
    result: CombinedOutput,
    inputs: list[SubtaskOutput],
) -> list[str]:
    """Check final response structure, source references, and task accounting."""

    errors: list[str] = []

    if not result.answer.strip():
        errors.append("The combined answer is empty.")
    if not 0.0 <= result.combination_confidence <= 1.0:
        errors.append("Combination confidence must be between 0 and 1.")
    if not result.confidence_reason.strip():
        errors.append("The confidence explanation is empty.")

    expected_sources = [item.task_id for item in inputs if item.status != "not_executed"]
    input_ids = [item.task_id for item in inputs]
    if len(input_ids) != len(set(input_ids)):
        errors.append("Input contains duplicate task IDs.")
    if len(result.source_task_ids) != len(set(result.source_task_ids)):
        errors.append("Output contains duplicate source task IDs.")
    if set(result.source_task_ids) != set(expected_sources):
        errors.append("Output source IDs do not match the tasks with returned results.")

    expected_unexecuted = {item.task_id for item in inputs if item.status == "not_executed"}
    if not expected_unexecuted.issubset(set(result.unexecuted_task_ids)):
        errors.append("Output does not account for every unexecuted input task.")

    expected_failed = {item.task_id for item in inputs if item.status == "failed"}
    if not expected_failed.issubset(set(result.failed_task_ids)):
        errors.append("Output does not account for every failed input task.")

    expected_partial = {item.task_id for item in inputs if item.status == "partial"}
    if not expected_partial.issubset(set(result.partial_task_ids)):
        errors.append("Output does not account for every partial input task.")

    return errors
