from execution.escalation_policy import EscalationPolicy


def test_low_impact_is_capped_at_medium():
    policy = EscalationPolicy().resolve(
        {"id": "s1", "impact_level": "low"},
        "small",
    )
    assert policy.max_tier == "medium"
    assert policy.next_tier("small", 0) == "medium"
    assert policy.next_tier("medium", 1) is None


def test_assigned_tier_is_never_downgraded():
    policy = EscalationPolicy().resolve(
        {"id": "s1", "impact_level": "low"},
        "large",
    )
    assert policy.max_tier == "large"
    assert policy.tier_ceiling_adjusted is True
    assert policy.next_tier("large", 0) is None


def test_node_override_and_structural_metadata_are_resolved():
    policy = EscalationPolicy(
        node_overrides={"s1": {"max_escalations": 0, "cross_check": True}}
    ).resolve(
        {
            "id": "s1",
            "impact_level": "high",
            "is_bottleneck": True,
            "dependency_impact": 0.9,
        },
        "medium",
    )
    assert policy.max_escalations == 0
    assert policy.cross_check is True
    assert policy.structural_priority is True
    assert policy.source == "node_override"


def test_model_call_budget_reserves_reviewer_call():
    policy = EscalationPolicy().resolve(
        {"id": "s1", "impact_level": "high"},
        "small",
    )
    allowed, reason = policy.can_start(
        attempt_count=0,
        model_call_count=10,
        elapsed_s=0.0,
        tier="small",
    )
    assert allowed is True
    assert reason is None

    allowed, reason = policy.can_start(
        attempt_count=0,
        model_call_count=11,
        elapsed_s=0.0,
        tier="small",
    )
    assert allowed is False
    assert reason == "model_call_budget_exhausted"

    # Disabling semantic review removes its one-call reservation.
    allowed, reason = policy.can_start(
        attempt_count=0,
        model_call_count=11,
        elapsed_s=0.0,
        tier="small",
        review_call_required=False,
    )
    assert allowed is True
    assert reason is None


def test_ensemble_budget_reserves_three_models_grouping_and_reviewer():
    policy = EscalationPolicy().resolve(
        {"id": "s1", "impact_level": "very_high"},
        "small",
    )
    allowed, reason = policy.can_start(
        attempt_count=0,
        model_call_count=7,
        elapsed_s=0.0,
        tier="ensemble",
    )
    assert allowed is True
    assert reason is None

    allowed, reason = policy.can_start(
        attempt_count=0,
        model_call_count=8,
        elapsed_s=0.0,
        tier="ensemble",
    )
    assert allowed is False
    assert reason == "model_call_budget_exhausted"
