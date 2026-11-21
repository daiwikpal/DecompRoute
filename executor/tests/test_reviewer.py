from execution.config import COMBINER_MODEL, SUPERVISOR_MODEL
from execution.reviewer import OllamaReviewer, REVIEW_OUTPUT_SCHEMA


class FakeOllamaClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def _context():
    return {
        "request_id": "review-test",
        "tier": "small",
        "task": {
            "id": "s1",
            "description": "Add 2 and 3.",
            "task_type": "arithmetic",
            "output_type": "number",
            "impact_level": "high",
            "depends_on": [],
            "inputs": [],
        },
        "parent_outputs": {},
        "candidate": {
            "status": "succeeded",
            "result": 5,
            "confidence": 0.9,
            "selected_model_tier": "small",
        },
    }


def test_reviewer_defaults_to_configured_reviewer_model():
    assert SUPERVISOR_MODEL == "gemma4:12b"
    assert SUPERVISOR_MODEL != COMBINER_MODEL
    assert OllamaReviewer().model_name == SUPERVISOR_MODEL


def test_reviewer_sends_context_and_returns_structured_verdict():
    client = FakeOllamaClient({
        "message": {
            "content": '{"verdict":"pass","confidence":0.96,"reason":"2 + 3 equals 5.","issues":[]}'
        },
        "prompt_eval_count": 100,
        "eval_count": 20,
        "total_duration": 80000000,
        "load_duration": 10000000,
    })
    reviewer = OllamaReviewer(client=client)

    result = reviewer.review(_context())

    assert result["review_status"] == "completed"
    assert result["verdict"] == "pass"
    assert result["confidence"] == 0.96
    assert result["reviewer_model"] == SUPERVISOR_MODEL
    assert result["executions"][0]["tier"] == "reviewer"
    assert result["executions"][0]["status"] == "succeeded"
    assert result["executions"][0]["total_tokens"] == 120

    request = client.calls[0]
    assert request["model"] == SUPERVISOR_MODEL
    assert request["format"] == REVIEW_OUTPUT_SCHEMA
    assert request["options"]["temperature"] == 0
    assert "Add 2 and 3." in request["messages"][1]["content"]
    assert '"result": 5' in request["messages"][1]["content"]


def test_reviewer_failure_returns_uncertain_and_failed_call_record():
    client = FakeOllamaClient({"message": {"content": "not json"}})
    result = OllamaReviewer(client=client).review(_context())

    assert result["review_status"] == "error"
    assert result["verdict"] == "uncertain"
    assert result["executions"][0]["tier"] == "reviewer"
    assert result["executions"][0]["status"] == "failed"
    assert "valid JSON" in result["reason"]


def test_reviewer_rejects_invalid_verdict_even_with_valid_json():
    client = FakeOllamaClient({
        "message": {
            "content": '{"verdict":"maybe","confidence":0.5,"reason":"Unsure.","issues":[]}'
        }
    })
    result = OllamaReviewer(client=client).review(_context())
    assert result["review_status"] == "error"
    assert result["verdict"] == "uncertain"
