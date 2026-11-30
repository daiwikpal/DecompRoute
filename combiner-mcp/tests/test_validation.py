from combiner.schemas import CombinedOutput, SubtaskOutput
from combiner.validation import validate_output


def test_valid_combined_output():
    inputs = [SubtaskOutput(task_id="s1", output=42)]
    result = CombinedOutput(
        answer="42",
        source_task_ids=["s1"],
        combination_confidence=0.9,
        confidence_reason="One complete result.",
    )
    assert validate_output(result, inputs) == []


def test_detects_empty_answer_and_source_mismatch():
    inputs = [SubtaskOutput(task_id="s1", output=42)]
    result = CombinedOutput(
        answer=" ",
        source_task_ids=["other"],
        combination_confidence=0.5,
        confidence_reason="Reason.",
    )
    errors = validate_output(result, inputs)
    assert "The combined answer is empty." in errors
    assert "Output source IDs do not match the tasks with returned results." in errors
