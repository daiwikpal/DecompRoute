import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from combiner import synthesis


TWO_NUMBERS = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 2,
    "maxItems": 2,
}


def install_response(monkeypatch, value):
    payload = {
        "answer": "Combined supplied values.",
        "result_value": value,
        "combination_confidence": 0.95,
        "confidence_reason": "The supplied values are available.",
    }

    chat = Mock(
        return_value=SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(payload))
        )
    )
    monkeypatch.setattr(synthesis, "chat", chat)
    return chat


def test_numeric_pair_is_accepted_and_schema_is_forwarded(monkeypatch):
    chat = install_response(monkeypatch, [86.4, 20.0])

    result = synthesis.synthesize(
        question="Return the final price, then the savings.",
        prepared_outputs={"subtask_outputs": []},
        output_type="list",
        result_schema=TWO_NUMBERS,
    )

    assert result["result_value"] == [86.4, 20.0]
    assert result["result_type"] == "list"
    assert len(result["executions"]) == 1
    assert result["executions"][0]["status"] == "succeeded"

    chat.assert_called_once()
    kwargs = chat.call_args.kwargs

    assert kwargs["format"]["properties"]["result_value"] == TWO_NUMBERS

    user_payload = json.loads(kwargs["messages"][1]["content"])
    assert user_payload["required_result_schema"] == TWO_NUMBERS


@pytest.mark.parametrize(
    "value",
    [
        [],
        [86.4],
        [86.4, 20.0, 1.0],
        [{"final_price": 86.4}, {"discount_savings": 20.0}],
        ["86.4", "20.0"],
    ],
)
def test_invalid_list_retains_failed_execution(monkeypatch, value):
    chat = install_response(monkeypatch, value)

    with pytest.raises(
        synthesis.CombinerSynthesisError,
        match="violates result_schema",
    ) as caught:
        synthesis.synthesize(
            question="Return exactly two numbers.",
            prepared_outputs={"subtask_outputs": []},
            output_type="list",
            result_schema=TWO_NUMBERS,
        )

    chat.assert_called_once()

    executions = caught.value.executions
    assert len(executions) == 1
    assert executions[0]["status"] == "failed"
    assert "violates result_schema" in executions[0]["error"]

    raw = json.loads(executions[0]["output_text"])
    assert raw["result_value"] == value


def test_empty_list_is_allowed_without_extra_constraints(monkeypatch):
    chat = install_response(monkeypatch, [])

    result = synthesis.synthesize(
        question="Return an empty list when there are no matches.",
        prepared_outputs={"subtask_outputs": []},
        output_type="list",
    )

    chat.assert_called_once()
    assert result["result_value"] == []
    assert result["executions"][0]["status"] == "succeeded"


def test_schema_requires_output_type_before_model_call(monkeypatch):
    chat = Mock()
    monkeypatch.setattr(synthesis, "chat", chat)

    with pytest.raises(ValueError, match="requires output_type"):
        synthesis.synthesize(
            question="Return two values.",
            prepared_outputs={},
            result_schema=TWO_NUMBERS,
        )

    chat.assert_not_called()


def test_schema_type_mismatch_fails_before_model_call(monkeypatch):
    chat = Mock()
    monkeypatch.setattr(synthesis, "chat", chat)

    with pytest.raises(ValueError, match="top-level type"):
        synthesis.synthesize(
            question="Return a list.",
            prepared_outputs={},
            output_type="list",
            result_schema={"type": "number"},
        )

    chat.assert_not_called()