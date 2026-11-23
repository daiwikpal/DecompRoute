import json
from types import SimpleNamespace

import pytest

from combiner import synthesis


def test_synthesis_parses_structured_response(monkeypatch):
    expected = {
        "answer": "There are 42 items.",
        "combination_confidence": 0.93,
        "confidence_reason": "Both subtask outputs agree.",
    }
    seen = {}

    def fake_chat(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(expected))
        )

    monkeypatch.setattr(synthesis, "chat", fake_chat)
    result = synthesis.synthesize(
        "How many items?",
        {"subtask_outputs": [{"task_id": "s1", "output": 42}]},
    )

    assert {key: result[key] for key in expected} == expected
    assert len(result["executions"]) == 1
    assert result["executions"][0]["status"] == "succeeded"
    assert seen["format"] == synthesis.OUTPUT_SCHEMA
    assert seen["stream"] is False


def test_synthesis_rejects_missing_answer(monkeypatch):
    def fake_chat(**kwargs):
        return SimpleNamespace(
            message=SimpleNamespace(content=json.dumps({
                "answer": "", "combination_confidence": 0.8,
                "confidence_reason": "Inputs agree.",
            }))
        )

    monkeypatch.setattr(synthesis, "chat", fake_chat)
    with pytest.raises(RuntimeError, match="no usable answer"):
        synthesis.synthesize("Question", {"subtask_outputs": []})


def test_synthesis_rejects_invalid_confidence(monkeypatch):
    def fake_chat(**kwargs):
        return SimpleNamespace(
            message=SimpleNamespace(content=json.dumps({
                "answer": "Answer", "combination_confidence": 1.5,
                "confidence_reason": "Inputs agree.",
            }))
        )

    monkeypatch.setattr(synthesis, "chat", fake_chat)
    with pytest.raises(RuntimeError, match="invalid combination confidence"):
        synthesis.synthesize("Question", {"subtask_outputs": []})


def test_synthesis_prompt_requires_grounded_language(monkeypatch):
    seen = {}
    expected = {
        "answer": "Rainfall was 12 mm over the first two weeks.",
        "combination_confidence": 0.65,
        "confidence_reason": "The period coverage is incomplete.",
    }

    def fake_chat(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=json.dumps(expected)))

    monkeypatch.setattr(synthesis, "chat", fake_chat)
    synthesis.synthesize("Analyze demand", {"subtask_outputs": []})
    prompt = seen["messages"][0]["content"]
    assert "Do not add qualitative labels" in prompt
    assert "Do not infer causation or impact" in prompt
    assert 'status "not_executed"' in prompt
