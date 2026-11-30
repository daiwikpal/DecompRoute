import pytest

from combiner.integrations.executor_adapter import adapt_executor_workflow


@pytest.fixture
def executor_case():
    decomposition = {
        "query": "Calculate the total items.",
        "terminal_id": "s2",
        "subtasks": [
            {
                "id": "s1",
                "description": "Determine items per box.",
                "task_type": "arithmetic",
                "output_name": "items_per_box",
                "output_type": "number",
                "depends_on": [],
                "is_terminal": False,
                "impact_level": "high",
                "inputs": [],
            },
            {
                "id": "s2",
                "description": "Multiply items per box by number of boxes.",
                "task_type": "reasoning",
                "output_name": "total_items",
                "output_type": "number",
                "depends_on": ["s1"],
                "is_terminal": True,
                "impact_level": "low",
                "inputs": [{"from_id": "s1", "name": "items_per_box", "type": "number"}],
            },
        ],
    }
    workflow_result = {
        "run_id": "demo-run-123",
        "query": "Calculate the total items.",
        "status": "succeeded",
        "terminal_id": "s2",
        "final_answer": 42,
        "needs_review": False,
        "execution_order": ["s1", "s2"],
        "initial_tiers": {"s1": "small", "s2": "medium"},
        "outputs": {"s1": 6, "s2": 42},
        "node_results": {
            "s1": {
                "node_id": "s1",
                "status": "succeeded",
                "result": 6,
                "confidence": 0.98,
                "effective_confidence": 0.97,
                "assigned_tier": "small",
                "final_attempt_tier": "small",
                "selected_model_tier": "small",
                "executions": [],
                "subtask": {"id": "s1", "inputs": []},
            },
            "s2": {
                "node_id": "s2",
                "status": "succeeded",
                "result": 42,
                "confidence": 0.94,
                "assigned_tier": "medium",
                "final_attempt_tier": "large",
                "selected_model_tier": "large",
                "cross_check": {"performed": True, "agreement": True},
                "subtask": {
                    "id": "s2",
                    "inputs": [
                        {"from_id": "s1", "name": "items_per_box", "type": "number", "result": 6}
                    ],
                },
            },
        },
        "accounting": {"total_model_calls": 2},
    }
    return decomposition, workflow_result


def test_adapts_actual_executor_workflow(executor_case):
    decomposition, workflow_result = executor_case

    payload = adapt_executor_workflow(decomposition, workflow_result)

    assert payload["user_question"] == decomposition["query"]
    assert [item["task_id"] for item in payload["subtask_outputs"]] == ["s1", "s2"]
    assert payload["subtask_outputs"][0]["task_type"] == "arithmetic"
    assert payload["subtask_outputs"][0]["status"] == "success"
    assert payload["subtask_outputs"][0]["output"] == 6
    assert payload["subtask_outputs"][0]["confidence"] == 0.97
    assert payload["subtask_outputs"][1]["depends_on"] == ["s1"]
    assert payload["subtask_outputs"][1]["is_terminal"] is True
    assert payload["subtask_outputs"][1]["metadata"]["executor"]["final_attempt_tier"] == "large"
    assert payload["subtask_outputs"][1]["metadata"]["resolved_inputs"][0]["result"] == 6
    assert payload["workflow_metadata"]["run_id"] == "demo-run-123"
    assert payload["workflow_metadata"]["initial_tiers"] == {"s1": "small", "s2": "medium"}


def test_rejects_incomplete_workflow_by_default(executor_case):
    decomposition, workflow_result = executor_case
    workflow_result["status"] = "failed"

    with pytest.raises(ValueError, match="allow_partial=True"):
        adapt_executor_workflow(decomposition, workflow_result)


def test_allows_partial_workflow_when_explicit(executor_case):
    decomposition, workflow_result = executor_case
    workflow_result["status"] = "failed"
    workflow_result["node_results"].pop("s2")
    workflow_result["execution_order"] = ["s1", "s2"]

    payload = adapt_executor_workflow(
        decomposition,
        workflow_result,
        allow_partial=True,
    )

    assert [item["task_id"] for item in payload["subtask_outputs"]] == ["s1", "s2"]
    assert payload["subtask_outputs"][0]["status"] == "success"
    assert payload["subtask_outputs"][1]["status"] == "not_executed"
    assert payload["subtask_outputs"][1]["output"] is None
    assert payload["workflow_metadata"]["allow_partial"] is True
    assert payload["workflow_metadata"]["unexecuted_task_ids"] == ["s2"]
    assert payload["workflow_metadata"]["combined_node_count"] == 1
    assert payload["workflow_metadata"]["normalized_task_count"] == 2


def test_rejects_mismatched_queries(executor_case):
    decomposition, workflow_result = executor_case
    workflow_result["query"] = "A different question"

    with pytest.raises(ValueError, match="do not match"):
        adapt_executor_workflow(decomposition, workflow_result)


def test_accepts_pydantic_like_plan(executor_case):
    decomposition, workflow_result = executor_case

    class PlanLike:
        def model_dump(self, mode="python"):
            return decomposition

    payload = adapt_executor_workflow(PlanLike(), workflow_result)
    assert payload["user_question"] == decomposition["query"]


def test_missing_decomposition_task_is_explicitly_accounted(executor_case):
    decomposition, workflow_result = executor_case
    workflow_result["status"] = "partial"
    workflow_result["node_results"].pop("s2")
    workflow_result["execution_order"] = ["s1"]

    payload = adapt_executor_workflow(
        decomposition, workflow_result, allow_partial=True
    )

    missing = next(
        item for item in payload["subtask_outputs"] if item["task_id"] == "s2"
    )
    assert missing["status"] == "not_executed"
    assert missing["output"] is None
    assert missing["description"] == "Multiply items per box by number of boxes."
    assert payload["workflow_metadata"]["expected_task_ids"] == ["s1", "s2"]
    assert payload["workflow_metadata"]["returned_task_ids"] == ["s1"]
    assert payload["workflow_metadata"]["unexecuted_task_ids"] == ["s2"]


def test_skipped_executor_node_maps_to_not_executed(executor_case):
    decomposition, workflow_result = executor_case
    workflow_result["status"] = "partial"
    workflow_result["node_results"]["s2"] = {
        "status": "skipped",
        "result": None,
        "subtask": {"id": "s2", "inputs": []},
    }

    payload = adapt_executor_workflow(
        decomposition, workflow_result, allow_partial=True
    )
    skipped = next(
        item for item in payload["subtask_outputs"] if item["task_id"] == "s2"
    )
    assert skipped["status"] == "not_executed"
    assert payload["workflow_metadata"]["unexecuted_task_ids"] == ["s2"]


def test_empty_node_results_are_accounted_without_fabricating_results(executor_case):
    decomposition, workflow_result = executor_case
    workflow_result["status"] = "partial"
    workflow_result["node_results"] = {}
    workflow_result["execution_order"] = []

    payload = adapt_executor_workflow(
        decomposition, workflow_result, allow_partial=True
    )
    assert [item["status"] for item in payload["subtask_outputs"]] == [
        "not_executed", "not_executed"
    ]
    assert payload["workflow_metadata"]["unexecuted_task_ids"] == ["s1", "s2"]
    assert payload["workflow_metadata"]["combined_node_count"] == 0


def test_success_workflow_with_missing_node_is_rejected_by_default(executor_case):
    decomposition, workflow_result = executor_case
    workflow_result["node_results"].pop("s2")
    workflow_result["execution_order"] = ["s1"]

    with pytest.raises(ValueError, match="Incomplete task IDs: s2") as exc_info:
        adapt_executor_workflow(decomposition, workflow_result, allow_partial=False)
    assert exc_info.value.incomplete_task_ids == ["s2"]


def test_partial_status_rejection_identifies_partial_and_missing_tasks(executor_case):
    decomposition, workflow_result = executor_case
    workflow_result["status"] = "partial"
    workflow_result["node_results"]["s2"]["status"] = "partial"
    workflow_result["node_results"].pop("s1")
    workflow_result["execution_order"] = ["s2"]

    with pytest.raises(ValueError) as exc_info:
        adapt_executor_workflow(decomposition, workflow_result, allow_partial=False)
    assert set(exc_info.value.incomplete_task_ids) == {"s1", "s2"}


def test_success_workflow_with_failed_node_is_rejected_by_default(executor_case):
    decomposition, workflow_result = executor_case
    workflow_result["node_results"]["s2"]["status"] = "failed"
    workflow_result["node_results"]["s2"]["result"] = None

    with pytest.raises(ValueError, match="Incomplete task IDs: s2"):
        adapt_executor_workflow(decomposition, workflow_result, allow_partial=False)
