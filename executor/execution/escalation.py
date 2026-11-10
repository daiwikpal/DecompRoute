"""Bounded escalation, fallback selection, and critical cross-checking."""

from __future__ import annotations

import time
from pathlib import Path
import re

from .accounting import summarize_executions
from .agreement import compare_attempts
from .config import (
    HIGH_CONFIDENCE_THRESHOLD,
    LOW_CONFIDENCE_THRESHOLD,
    TIERS,
)
from .persistence import save_execution_log
from .prompts import make_node_messages
from .records import ExecutionRecord
from .runner import execute_node

def _tier_index(tier: str) -> int:
    return TIERS.index(tier)

#This function returns the next tier to escalate to based on execution status, confidence, supervisor approval, and task impact, or None if no further escalation is required or allowed.
def _next_step(tier: str, confidence: float, impact: str, supervisor_passed: bool | None, status: str,) -> str | None:
    """Choose the next tier for failure or low-confidence escalation."""
    if status == "failed":
        if tier == "ensemble":
            return None

        return (
            "ensemble"
            if tier == "large"
            else TIERS[_tier_index(tier) + 1]
        )

    low = (confidence < LOW_CONFIDENCE_THRESHOLD or supervisor_passed is False)

    if not low:
        return None

    if tier == "ensemble":
        return None

    if impact == "low":
        return "medium" if tier == "small" else None

    return (
        "ensemble"
        if tier == "large"
        else TIERS[_tier_index(tier) + 1]
    )


def execute_with_escalation(node: dict, parent_outputs: dict, model_tier: str, 
                            *, 
                            request_id: str | None = None, 
                            impact: str | None = None, supervisor = None, 
                            output_dir: str | Path | None = "execution_outputs",) -> dict:
    """Escalate when needed, then optionally cross-check one critical result."""
    executor_started = time.perf_counter()
    
    if impact is None:
        impact = node.get("impact_level")

    if impact not in ("low", "high", "very_high"):
        raise ValueError(
            "Provide impact or node['impact_level'] as "
            "'low', 'high', or 'very_high'."
        )

    if model_tier not in (*TIERS, "ensemble"):
        raise ValueError(f"Unknown tier {model_tier!r}")

    base_id = request_id or node["id"]
    messages = make_node_messages(node, parent_outputs)

    tier = model_tier
    attempts = []
    execution_logs = []
    decisions = []
    
    # Shared only within this subtask execution.
    candidate_cache: dict[tuple, ExecutionRecord] = {}

    last_successful_result = None
    last_successful_tier = None
    last_successful_attempt_number = None
    initial_supervisor_passed = None
    initial_supervisor_confidence = None

    while True:
        attempt_id = f"{base_id}-{len(attempts) + 1}"
        
        supervision = None
        supervisor_passed = None
        supervisor_confidence = None

        result = execute_node(
            node,
            parent_outputs,
            tier,
            request_id=attempt_id,
            save=False,
            candidate_cache=candidate_cache,
        )

        execution_logs.extend(result["executions"])

        #SUPERVISION
        if supervisor is not None and result["status"] == "succeeded":
            supervision = supervisor(
                node=node,
                parent_outputs=parent_outputs,
                result=result,
                tier=tier,
                request_id=f"{attempt_id}-supervision",
            )

            supervisor_passed = supervision["passed"]
            supervisor_confidence = supervision["confidence"]
            
            if (supervisor_passed is not None and type(supervisor_passed) is not bool):
                raise ValueError("supervisor_passed must be True, False, or None.")

            if supervisor_confidence is not None:
                if (
                    type(supervisor_confidence) not in (int, float)
                    or not 0.0 <= supervisor_confidence <= 1.0
                ):
                    raise ValueError(
                        "supervisor_confidence must be a number between 0 and 1."
                    )

            execution_logs.extend(supervision.get("executions", []))
            
        attempts.append({
            "purpose": "execution",
            "outcome": result,
            "supervision": supervision,
        })
        
        if len(attempts) == 1:
            initial_supervisor_passed = supervisor_passed
            initial_supervisor_confidence = supervisor_confidence
        
        if result["status"] == "succeeded":
            last_successful_result = result.copy()
            last_successful_tier = tier
            last_successful_attempt_number = len(attempts)
        
        self_confidence = result.get("confidence")
        if self_confidence is None:
            self_confidence = 0.0

        # Supervisor scores apply only to the attempt they describe.
        decision_confidence = (
            supervisor_confidence
            if supervisor_confidence is not None
            else self_confidence
        )
        confidence_source = (
            "supervisor"
            if supervisor_confidence is not None
            else "self_reported"
        )

        next_tier = _next_step(
            tier,
            decision_confidence,
            impact,
            supervisor_passed,
            status=result["status"],
        )

        if next_tier is not None:
            decisions.append({
                "from_tier": tier,
                "to_tier": next_tier,
                "reason": (
                    "execution_failure"
                    if result["status"] == "failed"
                    else (
                        "supervisor_failure"
                        if supervisor_passed is False
                        else "low_confidence"
                    )
                ),
                "confidence_source": confidence_source,
            })

            tier = next_tier
            continue

        # No ordinary escalation remains.
        break

    fallback_used = (result["status"] != "succeeded" and last_successful_result is not None)

    if fallback_used:
        final_result = last_successful_result.copy()
        retained_tier = last_successful_tier
        retained_attempt_number = last_successful_attempt_number
    else:
        final_result = result.copy()
        retained_tier = tier
        retained_attempt_number = len(attempts)

    cross_check = {
        "performed": False,
        "trigger_confidence_source": None,
        "agreement": None,
        "resolution": "not_requested",
    }

    should_cross_check = (
        result["status"] == "succeeded"
        and impact == "very_high"
        and supervisor_passed is not False
        and decision_confidence >= HIGH_CONFIDENCE_THRESHOLD
        and tier != "ensemble"
    )

    if should_cross_check:
        check_tier = (
            "ensemble"
            if tier == "large"
            else TIERS[_tier_index(tier) + 1]
        )

        check_result = execute_node(
            node,
            parent_outputs,
            check_tier,
            request_id=f"{base_id}-cross-check",
            save=False,
            candidate_cache=candidate_cache,
        )
        
        execution_logs.extend(check_result["executions"])
        
        check_supervision = None
        
        if supervisor is not None and check_result["status"] == "succeeded":
            check_supervision = supervisor(
                node=node,
                parent_outputs=parent_outputs,
                result=check_result,
                tier=check_tier,
                request_id=f"{base_id}-cross-check-supervision",
            )

            execution_logs.extend(check_supervision.get("executions", []))
            
            check_passed = check_supervision["passed"]
            check_confidence = check_supervision["confidence"]

            if check_passed is not None and type(check_passed) is not bool:
                raise ValueError("supervisor_passed must be True, False, or None.")

            if check_confidence is not None:
                if (
                    type(check_confidence) not in (int, float)
                    or not 0.0 <= check_confidence <= 1.0
                ):
                    raise ValueError("supervisor_confidence must be a number between 0 and 1.")

        attempts.append({
            "purpose": "cross_check",
            "outcome": check_result,
            "supervision": check_supervision,
        })

        cross_check.update({
            "performed": True,
            "original_tier": tier,
            "check_tier": check_tier,
            "trigger_confidence": decision_confidence,
            "trigger_confidence_source": confidence_source,
        })
        
        check_has_supervisor_issue = (
            check_supervision is not None
            and (
                check_supervision["passed"] is False
                or (
                    check_supervision["confidence"] is not None
                    and check_supervision["confidence"]
                    < LOW_CONFIDENCE_THRESHOLD
                )
            )
        )

        if check_result["status"] != "succeeded":
            cross_check["resolution"] = "kept_original_check_failed"
            
        elif check_has_supervisor_issue:
            cross_check["resolution"] = ("kept_original_check_supervision_failed")

        else:
            comparison = compare_attempts(
                result,
                check_result,
                node,
                messages,
                request_id=base_id,
            )

            cross_check.update({
                "agreement": comparison["agreement"],
                "comparison_method": comparison["method"],
                "comparison_error": comparison["error"],
            })

            if comparison["execution"] is not None:
                execution_logs.append(comparison["execution"])

            if comparison["agreement"] is True:
                cross_check["resolution"] = "kept_original_agreement"

            elif comparison["agreement"] is False:
                final_result = check_result.copy()
                retained_tier = check_tier
                retained_attempt_number = len(attempts)
                cross_check["resolution"] = (
                    "used_higher_tier_unresolved_disagreement"
                )

            else:
                cross_check["resolution"] = (
                    "kept_original_comparison_failed"
                )

    retained_supervision = (attempts[retained_attempt_number - 1].get("supervision"))
    final_result["supervision"] = retained_supervision
    retained_supervisor_confidence = (retained_supervision.get("confidence")
        if retained_supervision is not None
        else None)

    final_confidence = (retained_supervisor_confidence
        if retained_supervisor_confidence is not None
        else final_result.get("confidence")
    )
    
    final_result["effective_confidence"] = final_confidence
    final_result["effective_confidence_source"] = (
        "supervisor"
        if retained_supervisor_confidence is not None
        else "self_reported"
    )

    final_failed = final_result["status"] != "succeeded"

    # Check supervisor concerns for whichever answer is retained.    
    unresolved_supervisor_issue = (
        retained_supervision is not None
        and (
            retained_supervision["passed"] is False
            or (
                retained_supervision["confidence"] is not None
                and retained_supervision["confidence"]
                < LOW_CONFIDENCE_THRESHOLD
            )
        )
    )

    cross_check_unresolved = (
        cross_check["performed"]
        and cross_check["agreement"] is not True
    )

    final_result["request_id"] = base_id
    final_result["assigned_tier"] = model_tier
    final_result["final_attempt_tier"] = retained_tier

    # All inference calls, including discarded attempts and comparisons.
    final_result["executions"] = execution_logs
    final_result["cross_check"] = cross_check
    
    # Replace any attempt-level accounting with whole-execution totals.
    final_result["accounting"] = summarize_executions(execution_logs)

    final_result["escalation"] = {
        "attempt_count": len(attempts),
        "fallback_used": fallback_used,
        "fallback_reason": ("Later escalation attempts failed; retained the latest successful answer."
            if fallback_used
            else None),
        "attempts": attempts,
        "decisions": decisions,
        "initial_supervisor_passed": initial_supervisor_passed,
        "initial_supervisor_confidence": initial_supervisor_confidence,
        "accepted_with_low_confidence": (
            not final_failed
            and (
                final_confidence is None
                or final_confidence < LOW_CONFIDENCE_THRESHOLD
                or unresolved_supervisor_issue
            )
        ),
        "needs_review": (
            fallback_used
            or final_failed
            or unresolved_supervisor_issue
            or cross_check_unresolved
            or final_confidence is None
            or final_confidence < LOW_CONFIDENCE_THRESHOLD
        ),
    }

    final_result["accounting"]["executor_wall_clock_s"] = (time.perf_counter() - executor_started)
        
    if output_dir is not None:
        node_filename = re.sub(r"[^A-Za-z0-9_.-]+","_",str(node["id"]),)
        save_execution_log(final_result, output_dir, str(base_id),filename=f"{node_filename}.json",)

    return final_result
