from types import SimpleNamespace

import pytest

from combiner.client import _extract_structured_result


def test_client_extracts_structured_content():
    result = SimpleNamespace(
        isError=False,
        structuredContent={"answer": "42", "combination_confidence": 0.9},
        content=[],
    )
    assert _extract_structured_result(result) == {
        "answer": "42",
        "combination_confidence": 0.9,
    }


def test_client_parses_text_content_fallback():
    result = SimpleNamespace(
        isError=False,
        structuredContent=None,
        content=[SimpleNamespace(text='{"answer": "42"}')],
    )
    assert _extract_structured_result(result) == {"answer": "42"}


def test_client_surfaces_mcp_tool_errors():
    result = SimpleNamespace(
        isError=True,
        structuredContent=None,
        content=[SimpleNamespace(text="Tool failed")],
    )
    with pytest.raises(RuntimeError, match="Tool failed"):
        _extract_structured_result(result)


def test_server_registers_combiner_and_optional_tools():
    from combiner import server

    expected = {
        "combine_subtask_outputs",
        "combine_executor_workflow",
        "validate_classification",
        "verify_math",
        "assess_qa",
        "run_code_tests",
    }
    registered = getattr(server.mcp, "registered_tools", None)
    if registered is not None:
        assert expected == set(registered)
    else:
        # On the real MCP SDK, the decorated functions remain module attributes.
        assert all(callable(getattr(server, name, None)) for name in expected)


def test_incomplete_executor_workflow_returns_structured_rejection(monkeypatch):
    from combiner import server
    from combiner.errors import IncompleteWorkflowError

    def reject(*args, **kwargs):
        raise IncompleteWorkflowError("partial")

    monkeypatch.setattr(server, "adapt_executor_workflow", reject)
    result = server.combine_executor_workflow(
        decomposition={}, workflow_result={"status": "partial"}, allow_partial=False
    )

    assert result["status"] == "rejected"
    assert result["error_code"] == "incomplete_workflow"
    assert result["workflow_status"] == "partial"
    assert result["allow_partial_required"] is True
    assert result["incomplete_task_ids"] == []


def test_no_usable_subtask_outputs_returns_structured_rejection():
    from combiner import server

    result = server.combine_subtask_outputs(
        user_question="Analyze events",
        subtask_outputs=[{
            "task_id": "events",
            "status": "not_executed",
            "output": None,
        }],
    )

    assert result["status"] == "rejected"
    assert result["error_code"] == "no_usable_subtask_outputs"
    assert result["unexecuted_task_ids"] == ["events"]


def test_executor_workflow_with_no_results_returns_structured_rejection(monkeypatch):
    from combiner import processor, server

    def unexpected_synthesize(*args, **kwargs):
        raise AssertionError("Synthesis must not run without any executed result.")

    monkeypatch.setattr(processor, "synthesize", unexpected_synthesize)
    decomposition = {
        "query": "Analyze demand and events",
        "subtasks": [{"id": "demand"}, {"id": "events"}],
    }
    workflow_result = {
        "query": "Analyze demand and events",
        "status": "partial",
        "node_results": {},
        "execution_order": [],
    }

    result = server.combine_executor_workflow(
        decomposition, workflow_result, allow_partial=True
    )
    assert result["status"] == "rejected"
    assert result["error_code"] == "no_usable_subtask_outputs"
    assert result["unexecuted_task_ids"] == ["demand", "events"]


def test_executor_partial_response_includes_missing_task_and_caps_confidence(
    monkeypatch,
):
    from combiner import processor, server

    decomposition = {
        "query": "Calculate the total items.",
        "subtasks": [
            {"id": "s1", "description": "Determine items per box.",
             "task_type": "arithmetic", "depends_on": []},
            {"id": "s2", "description": "Calculate the total items.",
             "task_type": "reasoning", "depends_on": ["s1"]},
        ],
    }
    workflow_result = {
        "query": "Calculate the total items.",
        "status": "partial",
        "execution_order": ["s1"],
        "node_results": {
            "s1": {"status": "succeeded", "result": 6, "confidence": 0.95}
        },
    }
    captured = {}

    def fake_synthesize(question, prepared_outputs, *, output_type=None, result_schema=None,):
        captured.update(prepared_outputs)
        return {
            "answer": "Six items per box were reported. The total task was not executed.",
            "combination_confidence": 0.95,
            "confidence_reason": "The returned result is internally consistent.",
            "executions": [],
        }

    monkeypatch.setattr(processor, "synthesize", fake_synthesize)
    result = server.combine_executor_workflow(
        decomposition, workflow_result, allow_partial=True
    )

    assert result["source_task_ids"] == ["s1"]
    assert result["unexecuted_task_ids"] == ["s2"]
    assert result["workflow_metadata"]["expected_task_ids"] == ["s1", "s2"]
    assert result["workflow_metadata"]["returned_task_ids"] == ["s1"]
    assert "Task s2 was not executed; no result is available." in result["unresolved_issues"]
    assert captured["unexecuted_task_ids"] == ["s2"]
    assert result["combination_confidence"] <= 0.64
    assert result["validation_errors"] == []


def test_default_gate_structures_missing_node_ids():
    from combiner import server

    decomposition = {
        "query": "Calculate the total items.",
        "subtasks": [{"id": "s1"}, {"id": "s2"}],
    }
    workflow_result = {
        "query": "Calculate the total items.",
        "status": "partial",
        "execution_order": ["s1"],
        "node_results": {
            "s1": {"status": "succeeded", "result": 6, "confidence": 0.95}
        },
    }

    result = server.combine_executor_workflow(
        decomposition, workflow_result, allow_partial=False
    )
    assert result["status"] == "rejected"
    assert result["error_code"] == "incomplete_workflow"
    assert result["workflow_status"] == "partial"
    assert result["allow_partial_required"] is True
    assert result["incomplete_task_ids"] == ["s2"]
