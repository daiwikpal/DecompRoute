from execution import escalation
from execution.supervisor import LLMReviewerPlaceholder, Supervisor
from execution.reviewer import OllamaReviewer
from execution.escalation_policy import EscalationPolicy


def _node(impact="high"):
    return {
        "id": "s1",
        "description": "Compute a number.",
        "task_type": "arithmetic",
        "output_type": "number",
        "impact_level": impact,
        "depends_on": [],
        "inputs": [],
        "is_bottleneck": False,
    }


def _outcome(value=5, confidence=0.8, status="succeeded", error=None, tier="small"):
    return {
        "node_id": "s1",
        "subtask": _node(),
        "assigned_tier": tier,
        "status": status,
        "result": value if status == "succeeded" else None,
        "confidence": confidence if status == "succeeded" else None,
        "selected_model_tier": tier if status == "succeeded" else None,
        "executions": ([{
            "tier": tier,
            "status": status,
            "error": error,
            "latency_s": 0.01,
        }]),
    }


def test_high_impact_placeholder_keeps_candidate_provisional(monkeypatch):
    monkeypatch.setattr(escalation, "execute_node", lambda *a, **k: _outcome())
    result = escalation.execute_with_escalation(
        _node("high"), {}, "small", supervisor=Supervisor(reviewer=LLMReviewerPlaceholder()), output_dir=None
    )
    assert result["status"] == "succeeded"
    assert result["accepted"] is False
    assert result["needs_review"] is True
    assert result["supervisor_verdict"] is None
    assert result["supervision"]["review_status"] == "not_configured"


def test_supervisor_pass_is_not_overwritten_by_candidate_confidence(monkeypatch):
    monkeypatch.setattr(escalation, "execute_node", lambda *a, **k: _outcome(confidence=0.4))

    class PassingSupervisor:
        def review(self, **kwargs):
            return {"verdict": "pass", "confidence": 0.95, "review_status": "completed"}

    result = escalation.execute_with_escalation(
        _node("high"), {}, "small", supervisor=PassingSupervisor(), output_dir=None
    )
    assert result["accepted"] is True
    assert result["candidate_confidence"] == 0.4
    assert result["supervisor_confidence"] == 0.95
    assert result["needs_review"] is False


def test_supervisor_exception_does_not_crash_and_never_passes(monkeypatch):
    monkeypatch.setattr(escalation, "execute_node", lambda *a, **k: _outcome())

    def broken_supervisor(**kwargs):
        raise RuntimeError("review service is down")

    result = escalation.execute_with_escalation(
        _node("high"), {}, "small", supervisor=broken_supervisor, output_dir=None
    )
    assert result["status"] == "succeeded"
    assert result["accepted"] is False
    assert result["supervision"]["review_status"] == "error"
    assert result["supervisor_verdict"] == "uncertain"
    assert result["needs_review"] is True


def test_transient_failure_retries_same_tier_without_escalating(monkeypatch):
    seen_tiers = []

    def fake_execute(node, parents, tier, **kwargs):
        seen_tiers.append(tier)
        if len(seen_tiers) == 1:
            return _outcome(status="failed", error="Connection refused", tier=tier)
        return _outcome(value=12, confidence=0.8, tier=tier)

    monkeypatch.setattr(escalation, "execute_node", fake_execute)
    class PassingSupervisor:
        def review(self, **kwargs):
            return {"review_status": "completed", "verdict": "pass", "confidence": 0.9}

    result = escalation.execute_with_escalation(
        _node("high"), {}, "small", supervisor=PassingSupervisor(), output_dir=None
    )
    assert seen_tiers == ["small", "small"]
    assert result["accepted"] is True  # the injected test reviewer explicitly passed
    assert result["escalation"]["escalation_count"] == 0
    assert result["escalation"]["same_tier_retries"][0]["count"] == 1


def test_supervisor_rejection_escalates_and_does_not_fallback_to_rejected_candidate(monkeypatch):
    seen_tiers = []

    def fake_execute(node, parents, tier, **kwargs):
        seen_tiers.append(tier)
        return _outcome(value=len(seen_tiers), confidence=0.9, tier=tier)

    class SequenceSupervisor:
        def __init__(self):
            self.calls = 0

        def review(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return {"verdict": "fail", "confidence": 0.9, "review_status": "completed"}
            return {"verdict": "pass", "confidence": 0.9, "review_status": "completed"}

    monkeypatch.setattr(escalation, "execute_node", fake_execute)
    result = escalation.execute_with_escalation(
        _node("high"), {}, "small", supervisor=SequenceSupervisor(), output_dir=None
    )
    assert seen_tiers == ["small", "medium"]
    assert result["accepted"] is True
    assert result["result"] == 2
    assert result["final_attempt_tier"] == "medium"


def test_low_impact_escalation_stops_at_medium(monkeypatch):
    seen_tiers = []

    def fake_execute(node, parents, tier, **kwargs):
        seen_tiers.append(tier)
        return _outcome(confidence=0.2, tier=tier)

    monkeypatch.setattr(escalation, "execute_node", fake_execute)
    result = escalation.execute_with_escalation(
        _node("low"), {}, "small", output_dir=None,
        supervisor=Supervisor(reviewer=LLMReviewerPlaceholder()),
        escalation_policy=EscalationPolicy(
            impact_overrides={"low": {"review_when_bottleneck": False}}
        ),
    )
    assert seen_tiers == ["small", "medium"]
    assert result["escalation"]["escalation_count"] == 1
    assert result["needs_review"] is True


def test_cross_tier_disagreement_does_not_select_higher_tier_automatically(monkeypatch):
    seen_tiers = []

    def fake_execute(node, parents, tier, **kwargs):
        seen_tiers.append(tier)
        value = {"small": 1, "medium": 2, "large": 2}[tier]
        return _outcome(value=value, confidence=0.95, tier=tier)

    monkeypatch.setattr(escalation, "execute_node", fake_execute)
    result = escalation.execute_with_escalation(
        _node("very_high"), {}, "small", output_dir=None,
        escalation_policy=EscalationPolicy(
            impact_overrides={"very_high": {"review_every_success": False}}
        ),
    )
    assert seen_tiers[:3] == ["small", "medium", "large"]
    assert result["cross_check"]["agreement"] is False
    assert result["cross_check"]["resolution"] == "higher_tiers_agree_but_original_disagrees"
    # The two higher tiers agree with each other, but rank is not correctness;
    # keep the original candidate and require review rather than auto-selecting.
    assert result["result"] == 1
    assert result["needs_review"] is True


def test_real_reviewer_call_is_included_in_escalation_accounting(monkeypatch):
    class FakeClient:
        def chat(self, **kwargs):
            return {
                "message": {
                    "content": '{"verdict":"pass","confidence":0.94,"reason":"The candidate matches the supplied task and inputs.","issues":[]}'
                },
                "prompt_eval_count": 80,
                "eval_count": 24,
                "total_duration": 100000000,
                "load_duration": 10000000,
            }

    candidate = _outcome(value=5, confidence=0.7)
    candidate["executions"] = [{
        "request_id": "s1-attempt-1",
        "tier": "small",
        "model": "qwen3:4b-q4_K_M",
        "status": "succeeded",
        "latency_s": 0.02,
        "prompt_tokens": 50,
        "completion_tokens": 10,
        "total_tokens": 60,
    }]
    monkeypatch.setattr(escalation, "execute_node", lambda *a, **k: candidate)

    supervisor = Supervisor(reviewer=OllamaReviewer(client=FakeClient()))
    result = escalation.execute_with_escalation(
        _node("high"), {}, "small", supervisor=supervisor, output_dir=None
    )

    assert result["accepted"] is True
    assert [item["tier"] for item in result["executions"]] == ["small", "reviewer"]
    assert result["accounting"]["model_call_count"] == 2
    assert result["accounting"]["total_tokens"]["total"] == 164


def test_router_feedback_uses_original_tier_not_successful_escalation(monkeypatch):
    seen_tiers = []

    def fake_execute(node, parents, tier, **kwargs):
        seen_tiers.append(tier)
        return _outcome(value=len(seen_tiers), confidence=0.8, tier=tier)

    class SequenceSupervisor:
        def __init__(self):
            self.calls = 0

        def review(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return {"review_status": "completed", "verdict": "fail", "confidence": 0.12}
            return {"review_status": "completed", "verdict": "pass", "confidence": 0.96}

    monkeypatch.setattr(escalation, "execute_node", fake_execute)
    result = escalation.execute_with_escalation(
        _node("high"), {}, "small", supervisor=SequenceSupervisor(), output_dir=None
    )

    assert seen_tiers == ["small", "medium"]
    assert result["final_attempt_tier"] == "medium"
    assert result["router_feedback"] == {
        "confidence": 0.12,
        "is_correct": False,
    }


def test_router_feedback_ignores_combiner_and_cross_check_attempts():
    attempts = [
        {
            "purpose": "cross_check",
            "tier": "small",
            "supervision": {"router_feedback": {"confidence": 0.99, "is_correct": True}},
        },
        {
            "purpose": "execution",
            "tier": "medium",
            "supervision": {"router_feedback": {"confidence": 0.99, "is_correct": True}},
        },
    ]
    assert escalation._router_feedback_for_assigned_tier(attempts, "small") is None
