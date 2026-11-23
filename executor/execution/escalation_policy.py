"""Impact-aware escalation policy and resource-budget resolution."""

from __future__ import annotations

from copy import deepcopy
import math
from dataclasses import dataclass, field
from typing import Any

from .config import (
    LOW_CONFIDENCE_THRESHOLD,
    MAX_EXECUTION_ATTEMPTS,
    MAX_EXECUTOR_WALL_CLOCK_S,
    MAX_MODEL_CALLS,
    MAX_SAME_TIER_RETRIES,
    TIER_ORDER,
)


DEFAULT_IMPACT_POLICIES: dict[str, dict[str, Any]] = {
    "low": {
        "max_escalations": 1,
        "max_tier": "medium",
        "review_every_success": False,
        "review_when_confidence_below": LOW_CONFIDENCE_THRESHOLD,
        "review_when_bottleneck": True,
        "cross_check": False,
    },
    "high": {
        "max_escalations": 2,
        "max_tier": "large",
        "review_every_success": True,
        "review_when_confidence_below": LOW_CONFIDENCE_THRESHOLD,
        "review_when_bottleneck": True,
        "cross_check": False,
    },
    "very_high": {
        "max_escalations": 3,
        "max_tier": "ensemble",
        "review_every_success": True,
        "review_when_confidence_below": LOW_CONFIDENCE_THRESHOLD,
        "review_when_bottleneck": True,
        "cross_check": True,
    },
}


@dataclass
class ResolvedEscalationPolicy:
    impact: str
    max_escalations: int
    max_tier: str
    review_every_success: bool
    review_when_confidence_below: float
    review_when_bottleneck: bool
    cross_check: bool
    max_attempts: int = MAX_EXECUTION_ATTEMPTS
    max_model_calls: int = MAX_MODEL_CALLS
    max_wall_clock_s: float = MAX_EXECUTOR_WALL_CLOCK_S
    max_same_tier_retries: int = MAX_SAME_TIER_RETRIES
    structural_priority: bool = False
    tier_ceiling_adjusted: bool = False
    source: str = "default"

    def should_review(self, node: dict, confidence: float | None) -> bool:
        if self.review_every_success:
            return True
        if confidence is None or confidence < self.review_when_confidence_below:
            return True
        if self.review_when_bottleneck and bool(node.get("is_bottleneck", False)):
            return True
        return False

    def next_tier(self, current_tier: str, escalation_count: int) -> str | None:
        if escalation_count >= self.max_escalations:
            return None
        current_index = TIER_ORDER.index(current_tier)
        ceiling_index = TIER_ORDER.index(self.max_tier)
        next_index = current_index + 1
        if next_index > ceiling_index:
            return None
        return TIER_ORDER[next_index]

    def can_start(
        self,
        *,
        attempt_count: int,
        model_call_count: int,
        elapsed_s: float,
        tier: str,
        review_call_required: bool = True,
    ) -> tuple[bool, str | None]:
        if attempt_count >= self.max_attempts:
            return False, "max_attempts_reached"
        if elapsed_s >= self.max_wall_clock_s:
            return False, "wall_clock_budget_exhausted"
        # Candidate execution reserves one call, or up to four for ensemble
        # (three candidates plus possible semantic grouping). Reserve one more
        # when the Supervisor's semantic reviewer is enabled.
        # An optional reviewer retry is budget-checked separately before it runs.
        reserve = (4 if tier == "ensemble" else 1) + int(review_call_required)
        if model_call_count + reserve > self.max_model_calls:
            return False, "model_call_budget_exhausted"
        return True, None


@dataclass
class EscalationPolicy:
    """Resolve task-specific policy without changing the router's starting tier.

    ``impact_overrides`` changes defaults per impact class. ``node_overrides``
    applies a final set of values to an individual node ID, which provides a
    simple extension point for experiments and policy learning.
    """

    impact_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    node_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    max_attempts: int = MAX_EXECUTION_ATTEMPTS
    max_model_calls: int = MAX_MODEL_CALLS
    max_wall_clock_s: float = MAX_EXECUTOR_WALL_CLOCK_S
    max_same_tier_retries: int = MAX_SAME_TIER_RETRIES

    def resolve(self, node: dict, initial_tier: str) -> ResolvedEscalationPolicy:
        impact = node.get("impact_level")
        if impact not in DEFAULT_IMPACT_POLICIES:
            raise ValueError("Node impact_level must be low, high, or very_high.")
        if initial_tier not in TIER_ORDER:
            raise ValueError(f"Unknown initial tier: {initial_tier!r}.")

        values = deepcopy(DEFAULT_IMPACT_POLICIES[impact])
        source = "default"
        if impact in self.impact_overrides:
            values.update(self.impact_overrides[impact])
            source = "impact_override"

        node_id = str(node.get("id", ""))
        if node_id in self.node_overrides:
            values.update(self.node_overrides[node_id])
            source = "node_override"

        # Dependency impact is structural DAG criticality, not real-world risk.
        dependency_impact = node.get("dependency_impact")
        structural_priority = bool(node.get("is_bottleneck", False))
        if type(dependency_impact) in (int, float):
            structural_priority = structural_priority or float(dependency_impact) >= 0.8

        max_tier = values.get("max_tier", initial_tier)
        if max_tier not in TIER_ORDER:
            raise ValueError(f"Invalid max_tier in escalation policy: {max_tier!r}.")
        tier_ceiling_adjusted = TIER_ORDER.index(max_tier) < TIER_ORDER.index(initial_tier)
        if tier_ceiling_adjusted:
            max_tier = initial_tier

        policy = ResolvedEscalationPolicy(
            impact=impact,
            max_escalations=int(values.get("max_escalations", 0)),
            max_tier=max_tier,
            review_every_success=bool(values.get("review_every_success", False)),
            review_when_confidence_below=float(
                values.get("review_when_confidence_below", LOW_CONFIDENCE_THRESHOLD)
            ),
            review_when_bottleneck=bool(values.get("review_when_bottleneck", False)),
            cross_check=bool(values.get("cross_check", False)),
            max_attempts=int(values.get("max_attempts", self.max_attempts)),
            max_model_calls=int(values.get("max_model_calls", self.max_model_calls)),
            max_wall_clock_s=float(values.get("max_wall_clock_s", self.max_wall_clock_s)),
            max_same_tier_retries=int(
                values.get("max_same_tier_retries", self.max_same_tier_retries)
            ),
            structural_priority=structural_priority,
            tier_ceiling_adjusted=tier_ceiling_adjusted,
            source=source,
        )
        self._validate(policy)
        return policy

    @staticmethod
    def _validate(policy: ResolvedEscalationPolicy) -> None:
        if policy.max_escalations < 0:
            raise ValueError("max_escalations cannot be negative.")
        if policy.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        if policy.max_model_calls < 1:
            raise ValueError("max_model_calls must be at least 1.")
        if not math.isfinite(policy.max_wall_clock_s) or policy.max_wall_clock_s <= 0:
            raise ValueError("max_wall_clock_s must be finite and positive.")
        if policy.max_same_tier_retries < 0:
            raise ValueError("max_same_tier_retries cannot be negative.")
        if (
            not math.isfinite(policy.review_when_confidence_below)
            or not 0.0 <= policy.review_when_confidence_below <= 1.0
        ):
            raise ValueError("review_when_confidence_below must be finite and between 0 and 1.")
