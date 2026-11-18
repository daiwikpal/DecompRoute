from combiner.processor import combine_outputs, prepare_subtask_outputs
from combiner.schemas import SubtaskOutput


def test_processor_synthesizes_and_preserves_sources(monkeypatch):
    captured = {}

    def fake_synthesize(question, prepared_outputs, *, output_type=None, result_schema=None,):
        captured["question"] = question
        captured["prepared"] = prepared_outputs
        return {
            "answer": "There are 42 items in total.",
            "combination_confidence": 0.91,
            "confidence_reason": "The two outputs complement each other.",
            "executions": [],
        }

    monkeypatch.setattr("combiner.processor.synthesize", fake_synthesize)

    outputs = [
        SubtaskOutput(
            task_id="s1",
            task_type="arithmetic",
            description="Items per box",
            output_name="items_per_box",
            output_type="number",
            output=6,
        ),
        SubtaskOutput(
            task_id="s2",
            task_type="reasoning",
            description="Number of boxes",
            output_name="box_count",
            output_type="number",
            output=7,
        ),
    ]
    metadata = {"run_id": "demo-1", "status": "succeeded"}

    result = combine_outputs("How many items?", outputs, metadata)

    assert result.answer == "There are 42 items in total."
    assert result.source_task_ids == ["s1", "s2"]
    assert result.combination_confidence == 0.91
    assert result.confidence_reason == "The two outputs complement each other."
    assert result.workflow_metadata == metadata
    assert result.validation_errors == []
    assert result.verification_results == []
    assert captured["question"] == "How many items?"
    assert len(captured["prepared"]["subtask_outputs"]) == 2


def test_processor_does_not_run_task_verifiers(monkeypatch):
    def fake_synthesize(question, prepared_outputs, *, output_type=None, result_schema=None,):
        # A plain scalar arithmetic result is passed through; it is not rejected
        # for not having the old custom expression/claimed_result wrapper.
        assert prepared_outputs["subtask_outputs"][0]["output"] == 36
        return {
            "answer": "36",
            "combination_confidence": 0.88,
            "confidence_reason": "The supplied outputs are consistent.",
            "executions": [],
        }

    monkeypatch.setattr("combiner.processor.synthesize", fake_synthesize)
    output = SubtaskOutput(task_id="s1", task_type="arithmetic", output=36)
    result = combine_outputs("What is the result?", [output])

    assert result.answer == "36"
    assert result.verification_results == []


def test_partial_status_is_preserved_as_an_issue():
    output = SubtaskOutput(
        task_id="s1",
        task_type="lookup",
        status="partial",
        output="Paris",
    )
    prepared = prepare_subtask_outputs([output])
    assert prepared["unresolved_issues"] == [
        "Task s1 returned a partial result."
    ]


def test_empty_and_duplicate_inputs_rejected():
    import pytest

    with pytest.raises(ValueError, match="At least one"):
        prepare_subtask_outputs([])

    repeated = [
        SubtaskOutput(task_id="s1", output=1),
        SubtaskOutput(task_id="s1", output=2),
    ]
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_subtask_outputs(repeated)


def test_pending_task_ids_from_workflow_metadata_are_explicit(monkeypatch):
    from combiner.processor import combine_outputs

    captured = {}

    def fake_synthesize(question, prepared_outputs, *, output_type=None, result_schema=None,):
        captured.update(prepared_outputs)
        return {
            "answer": "Demand was 120 trips; event analysis is unavailable.",
            "combination_confidence": 0.90,
            "confidence_reason": "The available output is internally consistent.",
            "executions": [],
        }

    monkeypatch.setattr("combiner.processor.synthesize", fake_synthesize)
    outputs = [
        SubtaskOutput(task_id="demand", output={"trips": 120}),
        SubtaskOutput(task_id="weather", output={"rain_mm": 4}, status="partial"),
    ]
    metadata = {
        "status": "partial",
        "expected_subtasks": 3,
        "completed_subtasks": 1,
        "pending_subtasks": ["events"],
        "failed_subtasks": [],
    }

    result = combine_outputs("Analyze demand and events", outputs, metadata)

    assert result.unexecuted_task_ids == ["events"]
    assert result.partial_task_ids == ["weather"]
    assert "Task events was not executed; no result is available." in result.unresolved_issues
    assert captured["unexecuted_task_ids"] == ["events"]
    assert result.combination_confidence <= 0.64
    assert "capped at 0.64" in result.confidence_reason
    assert result.validation_errors == []


def test_not_executed_inputs_are_not_reported_as_sources(monkeypatch):
    import pytest
    from combiner.errors import NoUsableSubtaskOutputsError
    from combiner.processor import combine_outputs

    output = SubtaskOutput(task_id="events", status="not_executed", output=None)
    with pytest.raises(NoUsableSubtaskOutputsError):
        combine_outputs("Analyze events", [output])


def test_failed_and_partial_task_states_are_returned_structurally(monkeypatch):
    def fake_synthesize(question, prepared_outputs,*, output_type=None, result_schema=None,):
        return {
            "answer": "Demand is 120 trips; the weather result is partial and events failed.",
            "combination_confidence": 0.92,
            "confidence_reason": "The available result is clear but incomplete.",
            "executions": [],
        }

    monkeypatch.setattr("combiner.processor.synthesize", fake_synthesize)
    outputs = [
        SubtaskOutput(task_id="demand", output={"trips": 120}),
        SubtaskOutput(task_id="weather", status="partial", output={"rain_mm": 4}),
        SubtaskOutput(task_id="events", status="failed", output={"error": "timeout"}),
    ]
    result = combine_outputs("Analyze the workflow", outputs, {"status": "partial"})

    assert result.failed_task_ids == ["events"]
    assert result.partial_task_ids == ["weather"]
    assert result.combination_confidence <= 0.64
    assert result.validation_errors == []


def test_expected_task_count_without_ids_is_not_silently_ignored(monkeypatch):
    def fake_synthesize(question, prepared_outputs, *, output_type=None, result_schema=None,):
        assert prepared_outputs["unidentified_unexecuted_count"] == 1
        assert any("1 additional unexecuted task" in issue
                   for issue in prepared_outputs["unresolved_issues"])
        return {
            "answer": "The supplied analysis is incomplete.",
            "combination_confidence": 0.95,
            "confidence_reason": "The returned outputs are consistent.",
            "executions": [],
        }

    monkeypatch.setattr("combiner.processor.synthesize", fake_synthesize)
    outputs = [
        SubtaskOutput(task_id="demand", output=120),
        SubtaskOutput(task_id="weather", output={"rain_mm": 12}),
    ]
    result = combine_outputs(
        "Analyze bike demand", outputs, {"expected_subtasks": 3, "status": "partial"}
    )

    assert result.unidentified_unexecuted_count == 1
    assert result.workflow_metadata["unidentified_unexecuted_count"] == 1
    assert result.combination_confidence <= 0.64
    assert result.validation_errors == []


def test_single_partial_task_uses_partial_only_confidence_ceiling(monkeypatch):
    def fake_synthesize(question, prepared_outputs, *, output_type=None, result_schema=None,):
        return {
            "answer": "A partial result is available.",
            "combination_confidence": 0.95,
            "confidence_reason": "The available result is consistent.",
            "executions": [],
        }

    monkeypatch.setattr("combiner.processor.synthesize", fake_synthesize)
    outputs = [
        SubtaskOutput(task_id="demand", output={"trips": 120}),
        SubtaskOutput(task_id="weather", status="partial", output={"rain_mm": 12}),
    ]
    result = combine_outputs("Analyze demand", outputs, {"status": "partial"})

    assert result.combination_confidence == 0.84
    assert result.unexecuted_task_ids == []
    assert result.failed_task_ids == []
    assert result.partial_task_ids == ["weather"]
