from execution.supervisor import LLMReviewerPlaceholder, Supervisor, run_deterministic_checks
from execution.reviewer import OllamaReviewer


def _node(output_type="number"):
    return {
        "id": "s1",
        "description": "Return a typed result.",
        "task_type": "arithmetic",
        "output_type": output_type,
        "impact_level": "high",
        "depends_on": [],
        "inputs": [],
    }


def _result(value=7, confidence=0.8):
    return {
        "status": "succeeded",
        "result": value,
        "confidence": confidence,
        "selected_model_tier": "small",
    }


def test_placeholder_does_not_claim_semantic_pass():
    review = Supervisor(reviewer=LLMReviewerPlaceholder()).review(
        node=_node(),
        parent_outputs={},
        result=_result(),
        tier="small",
        request_id="test-1",
    )
    assert review["review_status"] == "not_configured"
    assert review["verdict"] is None
    assert review["checks"]["output_type_matches"] is True


def test_deterministic_contract_failure_is_rejected():
    review = Supervisor().review(
        node=_node("number"),
        parent_outputs={},
        result=_result(value="not a number"),
        tier="small",
        request_id="test-2",
    )
    assert review["review_status"] == "completed"
    assert review["verdict"] == "fail"
    assert "output_type_matches" in review["issues"]


def test_boolean_false_is_a_valid_boolean_result():
    checks = run_deterministic_checks({
        "candidate": {
            "status": "succeeded",
            "result": False,
            "confidence": 0.7,
        },
        "task": {"output_type": "boolean", "depends_on": []},
        "parent_outputs": {},
    })
    assert checks["passed"] is True


def test_default_supervisor_uses_ollama_reviewer():
    assert isinstance(Supervisor().reviewer, OllamaReviewer)


def test_supervisor_passes_reviewer_execution_record_through():
    fake_client = _FakeOllamaClient({
        "message": {
            "content": '{"verdict":"pass","confidence":0.93,"reason":"The arithmetic is consistent.","issues":[]}'
        },
        "prompt_eval_count": 120,
        "eval_count": 32,
        "total_duration": 100000000,
        "load_duration": 10000000,
    })
    supervisor = Supervisor(reviewer=OllamaReviewer(client=fake_client, model_name="qwen3:4b-instruct"))
    review = supervisor.review(
        node=_node(),
        parent_outputs={},
        result=_result(value=7, confidence=0.8),
        tier="small",
        request_id="test-review-record",
    )
    assert review["verdict"] == "pass"
    assert review["reviewer_model"] == "qwen3:4b-instruct"
    assert len(review["executions"]) == 1
    assert review["executions"][0]["tier"] == "reviewer"
    assert review["executions"][0]["total_tokens"] == 152


class _FakeOllamaClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class _StaticRouterFeedbackReviewer:
    def __init__(self, verdict, confidence):
        self.verdict = verdict
        self.confidence = confidence

    def review(self, context):
        return {
            "review_status": "completed",
            "verdict": self.verdict,
            "confidence": self.confidence,
            "reason": "Test feedback.",
            "issues": [],
        }


def test_supervisor_exposes_two_field_router_feedback_on_pass():
    review = Supervisor(
        reviewer=_StaticRouterFeedbackReviewer("pass", 0.94)
    ).review(
        node=_node(),
        parent_outputs={},
        result=_result(),
        tier="small",
        request_id="router-feedback-pass",
    )
    assert review["router_feedback"] == {
        "confidence": 0.94,
        "is_correct": True,
    }


def test_supervisor_exposes_two_field_router_feedback_on_fail():
    review = Supervisor(
        reviewer=_StaticRouterFeedbackReviewer("fail", 0.12)
    ).review(
        node=_node(),
        parent_outputs={},
        result=_result(),
        tier="small",
        request_id="router-feedback-fail",
    )
    assert review["router_feedback"] == {
        "confidence": 0.12,
        "is_correct": False,
    }


def test_supervisor_does_not_emit_router_feedback_for_uncertain_review():
    review = Supervisor(
        reviewer=_StaticRouterFeedbackReviewer("uncertain", 0.5)
    ).review(
        node=_node(),
        parent_outputs={},
        result=_result(),
        tier="small",
        request_id="router-feedback-uncertain",
    )
    assert review["router_feedback"] is None
