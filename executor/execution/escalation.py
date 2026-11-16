"""Bounded supervision, impact-aware escalation, fallback, and cross-checking."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from .accounting import summarize_executions
from .agreement import compare_attempts
from .config import HIGH_CONFIDENCE_THRESHOLD, LOW_CONFIDENCE_THRESHOLD, TIER_ORDER
from .escalation_policy import EscalationPolicy, ResolvedEscalationPolicy
from .persistence import save_execution_log
from .prompts import make_node_messages
from .supervisor import Supervisor, normalize_supervision_result
from .runner import execute_node


def _classify_failure(result: dict) -> str:
    """Classify a failed execution so infrastructure faults do not waste tiers."""
    errors = [
        str(record.get("error", ""))
        for record in result.get("executions", [])
        if record.get("error")
    ]
    text = " ".join(errors).casefold()

    transient_markers = (
        "timeout", "timed out", "connection refused", "connection reset",
        "connecterror", "connectionerror", "temporarily unavailable",
        "server disconnected", "network is unreachable", "ollama server",
        "failed to connect", "remote protocol error",
    )
    malformed_markers = (
        "not valid json", "invalid json", "output type mismatch",
        "must be an object containing", "confidence must",
        "response was cut off", "unsupported output_type",
        "model returned an empty response",
    )

    if any(marker in text for marker in transient_markers):
        return "transient_infrastructure"
    if any(marker in text for marker in malformed_markers):
        return "malformed_output"
    if "dependency" in text or "parent output" in text:
        return "dependency_failure"
    return "unknown_execution_failure"


def _invoke_supervisor(
    supervisor: Any,
    *,
    node: dict,
    parent_outputs: dict,
    result: dict,
    tier: str,
    request_id: str,
) -> dict:
    """Call either a Supervisor object or the previous callback interface safely."""
    started = time.perf_counter()
    try:
        if hasattr(supervisor, "review"):
            payload = supervisor.review(
                node=node,
                parent_outputs=parent_outputs,
                result=result,
                tier=tier,
                request_id=request_id,
            )
        elif callable(supervisor):
            payload = supervisor(
                node=node,
                parent_outputs=parent_outputs,
                result=result,
                tier=tier,
                request_id=request_id,
            )
        else:
            raise TypeError("supervisor must be callable or expose review().")

        normalized = normalize_supervision_result(payload, request_id=request_id)
        normalized.setdefault("review_latency_s", time.perf_counter() - started)
        return normalized
    except Exception as exc:
        # A reviewer outage must never turn a model result into an execution crash
        # or silently approve it.
        return {
            "review_status": "error",
            "verdict": "uncertain",
            "passed": None,
            "confidence": None,
            "reason": f"Supervisor error: {type(exc).__name__}: {exc}",
            "checks": {},
            "issues": ["supervisor_exception"],
            "reviewer_model": None,
            "review_latency_s": time.perf_counter() - started,
            "request_id": request_id,
            "executions": [],
        }


def _skipped_supervision(request_id: str, reason: str) -> dict:
    return {
        "review_status": "skipped",
        "verdict": None,
        "passed": None,
        "confidence": None,
        "reason": reason,
        "checks": {},
        "issues": [],
        "reviewer_model": None,
        "review_latency_s": 0.0,
        "request_id": request_id,
        "executions": [],
    }


def _attempt_record(
    *,
    purpose: str,
    outcome: dict,
    supervision: dict,
    tier: str,
    decision: str | None = None,
) -> dict:
    return {
        "purpose": purpose,
        "tier": tier,
        "outcome": outcome,
        "supervision": supervision,
        "decision": decision,
    }


def _next_tier(policy: ResolvedEscalationPolicy, tier: str, escalation_count: int) -> str | None:
    return policy.next_tier(tier, escalation_count)


def _acceptance_decision(
    *,
    result: dict,
    supervision: dict,
    review_required: bool,
) -> tuple[str, str]:
    """Return (action, reason); semantic verdicts take precedence over self-confidence."""
    verdict = supervision.get("verdict")
    review_status = supervision.get("review_status")
    confidence = result.get("confidence")

    if result.get("status") != "succeeded":
        return "FAILURE", "execution_failed"
    if verdict == "pass":
        return "ACCEPT", "supervisor_pass"
    if verdict == "fail":
        return "ESCALATE", "supervisor_rejected_candidate"
    if verdict == "uncertain" or review_status == "error":
        return "ESCALATE", "supervisor_uncertain"

    # A missing confidence remains unknown. It is not silently converted to 0.
    if confidence is None:
        return "NEEDS_REVIEW", "confidence_unknown"
    if confidence < LOW_CONFIDENCE_THRESHOLD:
        return "ESCALATE", "low_candidate_confidence"

    if review_required and review_status in {"not_configured", "skipped"}:
        return "NEEDS_REVIEW", "semantic_review_unavailable"

    if review_required and verdict is None:
        return "NEEDS_REVIEW", "semantic_verdict_missing"

    return "ACCEPT", "confidence_sufficient_no_review_required"


def _run_supervision(
    *,
    supervisor: Any,
    policy: ResolvedEscalationPolicy,
    node: dict,
    parent_outputs: dict,
    result: dict,
    tier: str,
    request_id: str,
) -> tuple[dict, bool]:
    confidence = result.get("confidence")
    required = policy.should_review(node, confidence)
    if not required:
        return (
            _skipped_supervision(
                request_id,
                "Dynamic policy did not require semantic review for this candidate.",
            ),
            False,
        )

    review = _invoke_supervisor(
        supervisor,
        node=node,
        parent_outputs=parent_outputs,
        result=result,
        tier=tier,
        request_id=request_id,
    )
    return review, True


def _candidate_snapshot(
    result: dict,
    supervision: dict,
    tier: str,
    attempt_number: int,
    accepted: bool,
    review_required: bool,
) -> dict:
    return {
        "result": result.copy(),
        "supervision": supervision,
        "tier": tier,
        "attempt_number": attempt_number,
        "accepted": accepted,
        "review_required": review_required,
    }


def execute_with_escalation(
    node: dict,
    parent_outputs: dict,
    model_tier: str,
    *,
    request_id: str | None = None,
    impact: str | None = None,
    supervisor: Any | None = None,
    escalation_policy: EscalationPolicy | None = None,
    output_dir: str | Path | None = "execution_outputs",
) -> dict:
    """Execute a node under a resolved policy and bounded resource budgets.

    The router's assigned tier is never reduced. Semantic review failures,
    uncertainty, low confidence, transient service errors, and malformed output
    each follow different paths. The semantic reviewer can be injected as an
    object exposing ``review`` or as the legacy callable callback.
    """
    executor_started = time.perf_counter()

    if impact is not None:
        node = {**node, "impact_level": impact}
    if node.get("impact_level") not in ("low", "high", "very_high"):
        raise ValueError(
            "Provide impact or node['impact_level'] as 'low', 'high', or 'very_high'."
        )
    if model_tier not in TIER_ORDER:
        raise ValueError(f"Unknown tier {model_tier!r}")

    base_id = request_id or node["id"]
    messages = make_node_messages(node, parent_outputs)
    policy_resolver = escalation_policy or EscalationPolicy()
    policy = policy_resolver.resolve(node, model_tier)
    active_supervisor = supervisor if supervisor is not None else Supervisor()

    attempts: list[dict] = []
    execution_logs: list[dict] = []
    decisions: list[dict] = []
    candidate_cache: dict[tuple, Any] = {}
    accepted_candidate: dict | None = None
    last_candidate: dict | None = None
    tier = model_tier
    escalation_count = 0
    same_tier_retries: dict[tuple[str, str], int] = {}
    termination_reason = None
    budget_exhaustion_reason = None

    def run_candidate(run_tier: str, purpose: str) -> tuple[dict | None, dict | None, bool]:
        nonlocal budget_exhaustion_reason
        can_start, reason = policy.can_start(
            attempt_count=len(attempts),
            model_call_count=len(execution_logs),
            elapsed_s=time.perf_counter() - executor_started,
            tier=run_tier,
            review_call_required=bool(getattr(active_supervisor, "enabled", True)),
        )
        if not can_start:
            budget_exhaustion_reason = reason
            return None, None, False

        attempt_id = f"{base_id}-{len(attempts) + 1}"
        outcome = execute_node(
            node,
            parent_outputs,
            run_tier,
            request_id=attempt_id,
            save=False,
            candidate_cache=candidate_cache,
        )
        execution_logs.extend(outcome.get("executions", []))
        review, review_required = (None, False)
        if outcome.get("status") == "succeeded":
            review, review_required = _run_supervision(
                supervisor=active_supervisor,
                policy=policy,
                node=node,
                parent_outputs=parent_outputs,
                result=outcome,
                tier=run_tier,
                request_id=f"{attempt_id}-supervision",
            )
            execution_logs.extend(review.get("executions", []))
        else:
            review = _skipped_supervision(
                f"{attempt_id}-supervision",
                "Semantic review is skipped when model execution fails.",
            )

        attempts.append(
            _attempt_record(
                purpose=purpose,
                outcome=outcome,
                supervision=review,
                tier=run_tier,
            )
        )
        return outcome, review, review_required

    # Main execution / retry / escalation controller.
    while True:
        outcome, review, review_required = run_candidate(tier, "execution")
        if outcome is None:
            termination_reason = "resource_budget_exhausted"
            break

        attempt_number = len(attempts)
        if outcome.get("status") == "succeeded":
            action, reason = _acceptance_decision(
                result=outcome,
                supervision=review,
                review_required=review_required,
            )
            candidate = _candidate_snapshot(
                outcome,
                review,
                tier,
                attempt_number,
                accepted=(action == "ACCEPT"),
                review_required=review_required,
            )
            last_candidate = candidate
            if action == "ACCEPT":
                accepted_candidate = candidate
        else:
            action = "FAILURE"
            reason = _classify_failure(outcome)

        attempts[-1]["decision"] = action
        attempts[-1]["decision_reason"] = reason

        if action == "ACCEPT":
            termination_reason = "candidate_accepted"
            break

        if action == "NEEDS_REVIEW":
            termination_reason = reason
            break

        if action == "FAILURE":
            failure_kind = reason
            retry_key = (tier, failure_kind)
            retries_used = same_tier_retries.get(retry_key, 0)
            if (
                failure_kind in {"transient_infrastructure", "malformed_output"}
                and retries_used < policy.max_same_tier_retries
            ):
                same_tier_retries[retry_key] = retries_used + 1
                decisions.append({
                    "action": "RETRY_SAME_TIER",
                    "from_tier": tier,
                    "to_tier": tier,
                    "reason": failure_kind,
                    "retry_number": retries_used + 1,
                })
                continue

            if failure_kind == "transient_infrastructure":
                termination_reason = "transient_failure_after_retry"
                break
            if failure_kind == "dependency_failure":
                termination_reason = "dependency_failure"
                break

            next_tier = _next_tier(policy, tier, escalation_count)
            if next_tier is None:
                termination_reason = "execution_failed_no_escalation_remaining"
                break
            decisions.append({
                "action": "ESCALATE",
                "from_tier": tier,
                "to_tier": next_tier,
                "reason": failure_kind,
            })
            escalation_count += 1
            tier = next_tier
            continue

        # Rejected or uncertain semantic output, or low self-reported confidence.
        next_tier = _next_tier(policy, tier, escalation_count)
        if next_tier is None:
            termination_reason = f"{reason}_no_escalation_remaining"
            break
        decisions.append({
            "action": "ESCALATE",
            "from_tier": tier,
            "to_tier": next_tier,
            "reason": reason,
            "candidate_confidence": outcome.get("confidence"),
            "supervisor_confidence": review.get("confidence"),
            "supervisor_verdict": review.get("verdict"),
        })
        escalation_count += 1
        tier = next_tier

    # Prefer the last explicitly accepted result. If there is none, keep the
    # latest successful candidate for human review, but do not mark it accepted.
    fallback_used = False
    if accepted_candidate is not None:
        retained = accepted_candidate
        if last_candidate is not None and last_candidate["attempt_number"] > accepted_candidate["attempt_number"]:
            fallback_used = True
    elif last_candidate is not None:
        retained = last_candidate
        fallback_used = bool(attempts and attempts[-1]["outcome"].get("status") != "succeeded")
    else:
        if attempts:
            last_attempt = attempts[-1]
            retained = {
                "result": last_attempt["outcome"].copy(),
                "supervision": last_attempt["supervision"],
                "tier": last_attempt["tier"],
                "attempt_number": len(attempts),
                "accepted": False,
                "review_required": False,
            }
        else:
            retained = {
                "result": {
                    "node_id": node.get("id"),
                    "subtask": node,
                    "status": "failed",
                    "result": None,
                    "confidence": None,
                    "selected_model_tier": None,
                    "executions": [],
                    "error": budget_exhaustion_reason or "No execution was started.",
                },
                "supervision": _skipped_supervision(base_id, "No candidate was executed."),
                "tier": tier,
                "attempt_number": 0,
                "accepted": False,
                "review_required": False,
            }

    final_result = retained["result"].copy()
    retained_supervision = retained["supervision"]
    retained_tier = retained["tier"]
    retained_attempt_number = retained["attempt_number"]
    retained_review_required = retained["review_required"]

    cross_check = {
        "performed": False,
        "trigger_confidence_source": None,
        "agreement": None,
        "resolution": "not_requested",
        "follow_up_performed": False,
    }

    candidate_confidence = final_result.get("confidence")
    cross_check_allowed = (
        policy.cross_check
        and final_result.get("status") == "succeeded"
        and candidate_confidence is not None
        and candidate_confidence >= HIGH_CONFIDENCE_THRESHOLD
        and retained_tier != "ensemble"
        and retained_supervision.get("verdict") not in {"fail", "uncertain"}
    )

    def run_cross_check(check_tier: str, purpose: str) -> tuple[dict | None, dict | None, bool]:
        nonlocal budget_exhaustion_reason
        can_start, reason = policy.can_start(
            attempt_count=len(attempts),
            model_call_count=len(execution_logs),
            elapsed_s=time.perf_counter() - executor_started,
            tier=check_tier,
            review_call_required=bool(getattr(active_supervisor, "enabled", True)),
        )
        if not can_start:
            budget_exhaustion_reason = reason
            return None, None, False

        check_id = f"{base_id}-{purpose}-{len(attempts) + 1}"
        checked = execute_node(
            node,
            parent_outputs,
            check_tier,
            request_id=check_id,
            save=False,
            candidate_cache=candidate_cache,
        )
        execution_logs.extend(checked.get("executions", []))
        if checked.get("status") == "succeeded":
            checked_review, checked_review_required = _run_supervision(
                supervisor=active_supervisor,
                policy=policy,
                node=node,
                parent_outputs=parent_outputs,
                result=checked,
                tier=check_tier,
                request_id=f"{check_id}-supervision",
            )
            execution_logs.extend(checked_review.get("executions", []))
        else:
            checked_review = _skipped_supervision(
                f"{check_id}-supervision",
                "Semantic review is skipped when model execution fails.",
            )
            checked_review_required = False
        attempts.append(
            _attempt_record(
                purpose=purpose,
                outcome=checked,
                supervision=checked_review,
                tier=check_tier,
            )
        )
        return checked, checked_review, checked_review_required

    if cross_check_allowed:
        check_tier = TIER_ORDER[TIER_ORDER.index(retained_tier) + 1]
        check_result, check_supervision, check_review_required = run_cross_check(
            check_tier,
            "cross_check",
        )
        if check_result is None:
            cross_check.update({
                "resolution": "not_run_budget_exhausted",
                "budget_reason": budget_exhaustion_reason,
            })
        else:
            cross_check.update({
                "performed": True,
                "original_tier": retained_tier,
                "check_tier": check_tier,
                "trigger_candidate_confidence": candidate_confidence,
                "trigger_confidence_source": "candidate_self_reported",
            })

            if check_result.get("status") != "succeeded":
                cross_check["resolution"] = "unresolved_check_execution_failed"
            elif check_supervision.get("verdict") in {"fail", "uncertain"}:
                cross_check["resolution"] = "unresolved_check_supervision_concern"
            else:
                comparison = compare_attempts(
                    final_result,
                    check_result,
                    node,
                    messages,
                    request_id=f"{base_id}-cross-check-comparison",
                )
                cross_check.update({
                    "agreement": comparison["agreement"],
                    "comparison_method": comparison["method"],
                    "comparison_error": comparison["error"],
                })
                if comparison["execution"] is not None:
                    execution_logs.append(comparison["execution"])

                if comparison["agreement"] is True:
                    cross_check["resolution"] = "consistent_across_tiers"
                elif check_supervision.get("verdict") == "pass":
                    # An explicit semantic pass can approve this candidate;
                    # model tier alone never determines which answer is correct.
                    retained = _candidate_snapshot(
                        check_result,
                        check_supervision,
                        check_tier,
                        len(attempts),
                        accepted=True,
                        review_required=check_review_required,
                    )
                    final_result = check_result.copy()
                    retained_supervision = check_supervision
                    retained_tier = check_tier
                    retained_attempt_number = len(attempts)
                    retained_review_required = check_review_required
                    cross_check["resolution"] = "supervisor_approved_check_candidate"
                elif comparison["agreement"] is False:
                    cross_check["resolution"] = "unresolved_disagreement"
                    # One further tier is useful as a consistency signal, but
                    # it cannot overrule an earlier candidate by rank alone.
                    followup_tier = _next_tier(policy, check_tier, escalation_count)
                    if followup_tier is not None:
                        followup_result, followup_supervision, followup_review_required = run_cross_check(
                            followup_tier,
                            "cross_check_follow_up",
                        )
                        if followup_result is not None:
                            cross_check["follow_up_performed"] = True
                            decisions.append({
                                "action": "CROSS_CHECK_FOLLOW_UP",
                                "from_tier": check_tier,
                                "to_tier": followup_tier,
                                "reason": "cross_tier_disagreement",
                            })
                            if followup_result.get("status") == "succeeded":
                                followup_comparison = compare_attempts(
                                    final_result,
                                    followup_result,
                                    node,
                                    messages,
                                    request_id=f"{base_id}-cross-check-follow-up-original-comparison",
                                )
                                check_followup_comparison = compare_attempts(
                                    check_result,
                                    followup_result,
                                    node,
                                    messages,
                                    request_id=f"{base_id}-cross-check-follow-up-check-comparison",
                                )
                                cross_check["follow_up_agreement_with_original"] = followup_comparison["agreement"]
                                cross_check["follow_up_agreement_with_check"] = check_followup_comparison["agreement"]
                                cross_check["follow_up_comparison_method"] = followup_comparison["method"]
                                if followup_comparison["execution"] is not None:
                                    execution_logs.append(followup_comparison["execution"])
                                if check_followup_comparison["execution"] is not None:
                                    execution_logs.append(check_followup_comparison["execution"])

                                if followup_supervision.get("verdict") == "pass":
                                    final_result = followup_result.copy()
                                    retained_supervision = followup_supervision
                                    retained_tier = followup_tier
                                    retained_attempt_number = len(attempts)
                                    retained_review_required = followup_review_required
                                    retained = _candidate_snapshot(
                                        followup_result,
                                        followup_supervision,
                                        followup_tier,
                                        len(attempts),
                                        accepted=True,
                                        review_required=followup_review_required,
                                    )
                                    cross_check["resolution"] = "supervisor_approved_follow_up_candidate"
                                elif followup_comparison["agreement"] is True:
                                    cross_check["resolution"] = "two_tiers_consistent_with_original"
                                elif check_followup_comparison["agreement"] is True:
                                    cross_check["resolution"] = "higher_tiers_agree_but_original_disagrees"
                                else:
                                    cross_check["resolution"] = "unresolved_after_follow_up"
                        else:
                            cross_check["follow_up_budget_reason"] = budget_exhaustion_reason
                else:
                    cross_check["resolution"] = "unresolved_comparison_failed"

    # Resolve final status and audit metadata. A candidate can be available for
    # downstream execution while remaining provisional and marked for review.
    final_supervisor_verdict = retained_supervision.get("verdict")
    final_supervisor_confidence = retained_supervision.get("confidence")
    final_confidence = final_result.get("confidence")
    final_failed = final_result.get("status") != "succeeded"

    reviewer_unavailable = (
        retained_review_required
        and retained_supervision.get("review_status") in {"not_configured", "skipped"}
    )
    unresolved_supervisor_issue = (
        retained_supervision.get("review_status") == "error"
        or final_supervisor_verdict in {"fail", "uncertain"}
        or (retained_review_required and final_supervisor_verdict is None)
    )
    cross_check_unresolved = (
        cross_check["performed"]
        and cross_check["resolution"] in {
            "unresolved_check_execution_failed",
            "unresolved_check_supervision_concern",
            "unresolved_disagreement",
            "unresolved_after_follow_up",
            "higher_tiers_agree_but_original_disagrees",
            "unresolved_comparison_failed",
        }
    )
    accepted = bool(retained.get("accepted", False))
    if final_supervisor_verdict == "pass":
        accepted = True
    elif retained_review_required and final_supervisor_verdict is None:
        accepted = False
    elif final_supervisor_verdict in {"fail", "uncertain"}:
        accepted = False

    needs_review = (
        final_failed
        or fallback_used
        or unresolved_supervisor_issue
        or reviewer_unavailable
        or cross_check_unresolved
        or (final_confidence is None)
        or (
            final_supervisor_verdict != "pass"
            and final_confidence is not None
            and final_confidence < LOW_CONFIDENCE_THRESHOLD
        )
        or (policy.structural_priority and not accepted)
    )

    final_result.update({
        "request_id": base_id,
        "assigned_tier": model_tier,
        "final_attempt_tier": retained_tier,
        "accepted": accepted,
        "needs_review": needs_review,
        "supervision": retained_supervision,
        "candidate_confidence": final_confidence,
        "supervisor_confidence": final_supervisor_confidence,
        "supervisor_verdict": final_supervisor_verdict,
        # Backwards-compatible aliases; candidate and reviewer confidence are
        # deliberately not averaged or substituted for one another.
        "effective_confidence": final_confidence,
        "effective_confidence_source": "candidate_self_reported",
        "executions": execution_logs,
        "cross_check": cross_check,
        "accounting": summarize_executions(execution_logs),
        "escalation": {
            "attempt_count": len(attempts),
            "escalation_count": escalation_count,
            "fallback_used": fallback_used,
            "fallback_reason": (
                "A later attempt did not produce an accepted candidate; retained the last accepted candidate."
                if fallback_used and accepted_candidate is not None
                else "No candidate passed the acceptance gate; retained the latest successful candidate for review."
                if fallback_used
                else None
            ),
            "attempts": attempts,
            "decisions": decisions,
            "termination_reason": termination_reason,
            "budget_exhaustion_reason": budget_exhaustion_reason,
            "same_tier_retries": [
                {"tier": key[0], "failure_kind": key[1], "count": value}
                for key, value in sorted(same_tier_retries.items())
            ],
            "policy": {
                "impact": policy.impact,
                "max_escalations": policy.max_escalations,
                "max_tier": policy.max_tier,
                "max_attempts": policy.max_attempts,
                "max_model_calls": policy.max_model_calls,
                "max_wall_clock_s": policy.max_wall_clock_s,
                "max_same_tier_retries": policy.max_same_tier_retries,
                "review_every_success": policy.review_every_success,
                "cross_check": policy.cross_check,
                "structural_priority": policy.structural_priority,
                "tier_ceiling_adjusted": policy.tier_ceiling_adjusted,
                "source": policy.source,
            },
            "accepted_with_low_confidence": (
                accepted
                and final_confidence is not None
                and final_confidence < LOW_CONFIDENCE_THRESHOLD
            ),
            "needs_review": needs_review,
        },
    })

    final_result["accounting"]["executor_wall_clock_s"] = (
        time.perf_counter() - executor_started
    )

    if output_dir is not None:
        node_filename = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(node["id"]))
        save_execution_log(
            final_result,
            output_dir,
            str(base_id),
            filename=f"{node_filename}.json",
        )

    return final_result
