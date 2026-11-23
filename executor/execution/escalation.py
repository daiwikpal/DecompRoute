"""Bounded supervision, impact-aware escalation, fallback, and cross-checking."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any
import asyncio

from .combiner_adapter import generate_combiner_candidate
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
            "router_feedback": None,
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
        "router_feedback": None,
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


def _router_feedback_for_assigned_tier(
    attempts: list[dict],
    assigned_tier: str,
) -> dict | None:
    """Return the first conclusive review for the Router-selected tier.

    A later escalated tier or a cross-check must not be credited to the
    original Router decision. A same-tier retry remains eligible.
    """
    for attempt in attempts:
        if attempt.get("purpose") != "execution":
            continue
        if attempt.get("tier") != assigned_tier:
            continue

        supervision = attempt.get("supervision") or {}
        feedback = supervision.get("router_feedback")
        if not isinstance(feedback, dict):
            continue

        is_correct = feedback.get("is_correct")
        if type(is_correct) is not bool:
            continue

        confidence = feedback.get("confidence")
        if confidence is not None:
            if type(confidence) not in (int, float):
                continue
            if not 0.0 <= float(confidence) <= 1.0:
                continue
            confidence = float(confidence)

        return {"confidence": confidence, "is_correct": is_correct}

    return None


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
    if review_status == "error":
        return "NEEDS_REVIEW", "supervisor_error"
    if verdict == "pass":
        supervisor_confidence = supervision.get("confidence")
        if supervisor_confidence is None:
            return "NEEDS_REVIEW", "supervisor_confidence_unknown"
        if supervisor_confidence < LOW_CONFIDENCE_THRESHOLD:
            return "ESCALATE", "low_supervisor_confidence"
        return "ACCEPT", "supervisor_pass"  
    if verdict == "fail":
        return "ESCALATE", "supervisor_rejected_candidate"
    if verdict == "uncertain":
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

    return "ACCEPT", "candidate_confidence_sufficient"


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


def _review_combiner_candidate(
    *,
    supervisor: Any,
    policy: ResolvedEscalationPolicy,
    node: dict,
    parent_outputs: dict,
    result: dict,
    tier: str,
    request_id: str,
    executor_started: float,
    execution_logs: list[dict],
    decisions: list[dict],
) -> tuple[dict, str | None]:
    """Review one Combiner candidate, retrying reviewer errors once.

    Mutates execution_logs and decisions.
    Returns (final_review, budget_exhaustion_reason).

    Review is mandatory for a successful Combiner candidate.
    This helper never regenerates the candidate or escalates its tier.
    """

    if result.get("status") != "succeeded":
        return (
            _skipped_supervision(
                request_id,
                "Semantic review is skipped because Combiner execution failed.",
            ),
            None,
        )

    if not bool(getattr(supervisor, "enabled", True)):
        decisions.append({
            "action": "COMBINER_REVIEW_UNAVAILABLE",
            "tier": tier,
            "reason": "supervisor_disabled",
        })

        return (
            _skipped_supervision(
                request_id,
                "Combiner output requires semantic review, "
                "but the supervisor is disabled.",
            ),
            None,
        )

    def blocked_reason() -> str | None:
        if len(execution_logs) + 1 > policy.max_model_calls:
            return "model_call_budget_exhausted"

        if (
            time.perf_counter() - executor_started
            >= policy.max_wall_clock_s
        ):
            return "wall_clock_budget_exhausted"

        return None

    # Initial review, followed by at most one reviewer-only retry.
    for review_index in range(2):
        reason = blocked_reason()

        if reason is not None:
            decisions.append({
                "action": (
                    "COMBINER_REVIEW_BLOCKED"
                    if review_index == 0
                    else "REVIEWER_RETRY_BLOCKED"
                ),
                "tier": tier,
                "reason": reason,
                "candidate_request_id": result.get("request_id"),
            })

            if review_index == 0:
                return (
                    _skipped_supervision(
                        request_id,
                        "Required Combiner review was blocked "
                        f"by the resource budget: {reason}.",
                    ),
                    reason,
                )

            # Preserve the initial errored review when retry is blocked.
            return review, reason

        if review_index == 1:
            decisions.append({
                "action": "RETRY_REVIEWER",
                "tier": tier,
                "reason": "reviewer_error",
                "retry_number": 1,
                "candidate_request_id": result.get("request_id"),
            })

        review_request_id = (
            request_id
            if review_index == 0
            else f"{request_id}-retry-1"
        )

        review = _invoke_supervisor(
            supervisor,
            node=node,
            parent_outputs=parent_outputs,
            result=result,
            tier=tier,
            request_id=review_request_id,
        )

        execution_logs.extend(review.get("executions", []))

        if review.get("review_status") != "error":
            return review, None

    return review, None


def execute_combiner_node(
    *,
    node: dict,
    parent_outputs: dict,
    parent_results: dict,
    original_query: str,
    model_tier: str,
    request_id: str,
    supervisor: Any | None = None,
    escalation_policy: EscalationPolicy | None = None,
    output_dir: str | Path | None = "execution_outputs",
) -> dict:
    """Generate and review one Combiner candidate without tier escalation."""

    # This wrapper is for the current synchronous orchestration.
    # Refuse nested event-loop execution before starting any model call.
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            "execute_combiner_node() requires a synchronous caller. "
            "An async workflow needs an async integration instead."
        )

    started = time.perf_counter()

    if node.get("impact_level") not in {"low", "high", "very_high"}:
        raise ValueError("Combiner node has an invalid impact_level.")

    if model_tier not in TIER_ORDER:
        raise ValueError(f"Unknown tier {model_tier!r}")

    policy_resolver = escalation_policy or EscalationPolicy()
    policy = policy_resolver.resolve(node, model_tier)
    active_supervisor = (
        supervisor if supervisor is not None else Supervisor()
    )

    execution_logs: list[dict] = []
    decisions: list[dict] = []
    attempts: list[dict] = []
    budget_reason = None
    accounting_incomplete = False
    attempt_count = 0

    result = {
        "node_id": node["id"],
        "subtask": node,
        "request_id": request_id,
        "execution_route": "combiner",
        "status": "failed",
        "result": None,
        "confidence": None,
        "candidate_confidence": None,
        "effective_confidence": None,
        "effective_confidence_source": "unknown",
        "combination_confidence": None,
        "combination_confidence_reason": None,
        "parent_confidences": [],
        "parent_review_task_ids": [],
        "executions": [],
        "error": None,
    }

    # One synthesis call plus one mandatory semantic-review call.
    # The optional reviewer retry is checked immediately before it runs.
    if policy.max_attempts < 1:
        budget_reason = "max_attempts_reached"
    elif time.perf_counter() - started >= policy.max_wall_clock_s:
        budget_reason = "wall_clock_budget_exhausted"
    elif policy.max_model_calls < 2:
        budget_reason = "model_call_budget_exhausted"

    if budget_reason is not None:
        result["error"] = budget_reason
        decisions.append({
            "action": "COMBINER_EXECUTION_BLOCKED",
            "tier": model_tier,
            "reason": budget_reason,
        })
    else:
        attempt_count = 1

        decisions.append({
            "action": "RUN_COMBINER",
            "tier": model_tier,
            "reason": "multi_parent_synthesis",
        })

        try:
            result = asyncio.run(
                generate_combiner_candidate(
                    node=node,
                    parent_results=parent_results,
                    original_query=original_query,
                    request_id=request_id,
                )
            )
            execution_logs.extend(result["executions"])

        except Exception as exc:
            # A transport failure may occur after server-side generation.
            # Do not claim that missing records prove zero calls occurred.
            accounting_incomplete = True
            result["error"] = f"{type(exc).__name__}: {exc}"

            decisions.append({
                "action": "COMBINER_CALL_FAILED",
                "tier": model_tier,
                "reason": "combiner_call_or_response_error",
                "accounting_incomplete": True,
            })

    if result.get("status") == "succeeded":
        review, review_budget_reason = _review_combiner_candidate(
            supervisor=active_supervisor,
            policy=policy,
            node=node,
            parent_outputs=parent_outputs,
            result=result,
            tier=model_tier,
            request_id=f"{request_id}-supervision",
            executor_started=started,
            execution_logs=execution_logs,
            decisions=decisions,
        )

        if review_budget_reason is not None:
            budget_reason = review_budget_reason

        review_required = True

    else:
        review = _skipped_supervision(
            f"{request_id}-supervision",
            "No successful Combiner candidate is available for review.",
        )
        review_required = False

    action, acceptance_reason = _acceptance_decision(
        result=result,
        supervision=review,
        review_required=review_required,
    )

    # No generation retry or tier escalation in the initial Combiner path.
    if action == "ESCALATE":
        decisions.append({
            "action": "COMBINER_ESCALATION_NOT_IMPLEMENTED",
            "tier": model_tier,
            "reason": acceptance_reason,
        })

    accepted = action == "ACCEPT"

    parent_review_ids = list(
        result.get("parent_review_task_ids") or []
    )

    # Also preserve partial/failed/unexecuted input accounting.
    combined = result.get("combiner") or {}
    incomplete_parent_ids = list(dict.fromkeys([
        *(combined.get("partial_task_ids") or []),
        *(combined.get("failed_task_ids") or []),
        *(combined.get("unexecuted_task_ids") or []),
    ]))

    review_reasons = []

    if not accepted:
        review_reasons.append(acceptance_reason)

    if budget_reason is not None:
        review_reasons.append(budget_reason)

    if parent_review_ids:
        review_reasons.append("parent_results_require_review")

    if incomplete_parent_ids:
        review_reasons.append("incomplete_parent_results")

    if accounting_incomplete:
        review_reasons.append("combiner_accounting_incomplete")

    review_reasons = list(dict.fromkeys(review_reasons))
    needs_review = bool(review_reasons)

    if budget_reason is not None:
        termination_reason = "resource_budget_exhausted"
    elif result.get("status") != "succeeded":
        termination_reason = "combiner_execution_failed"
    elif accepted:
        termination_reason = "combiner_candidate_accepted"
    else:
        termination_reason = acceptance_reason

    if attempt_count:
        attempts.append({
            "purpose": "combiner_synthesis",
            "tier": model_tier,
            "execution_route": "combiner",
            "status": result.get("status"),
            "decision": action,
            "decision_reason": acceptance_reason,
            "supervision": review,
        })

    accounting = summarize_executions(execution_logs)
    accounting["executor_wall_clock_s"] = (
        time.perf_counter() - started
    )
    accounting["complete"] = not accounting_incomplete
    accounting["known_model_call_count"] = len(execution_logs)

    if accounting_incomplete:
        accounting["model_call_count"] = None

        # Known records remain available, but aggregate totals are unknown.
        for field in (
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "latency_s",
            "server_total_s",
        ):
            accounting[field]["total"] = None
            accounting[field]["complete"] = False

    result.update({
        "request_id": request_id,
        "assigned_tier": model_tier,
        "final_attempt_tier": model_tier,
        "execution_route": "combiner",
        "accepted": accepted,
        "acceptance_reason": acceptance_reason,
        "needs_review": needs_review,
        "review_reasons": review_reasons,
        "supervision": review,
        "supervisor_confidence": review.get("confidence"),
        "supervisor_verdict": review.get("verdict"),
        "router_feedback": None,
        "executions": execution_logs,
        "accounting_incomplete": accounting_incomplete,
        "accounting": accounting,
        "incomplete_parent_task_ids": incomplete_parent_ids,
        "cross_check": {
            "performed": False,
            "resolution": "not_requested",
            "follow_up_performed": False,
        },
        "escalation": {
            "attempt_count": attempt_count,
            "escalation_count": 0,
            "fallback_used": False,
            "fallback_reason": None,
            "attempts": attempts,
            "decisions": decisions,
            "termination_reason": termination_reason,
            "budget_exhaustion_reason": budget_reason,
            "same_tier_retries": [],
            "accepted_with_low_confidence": False,
            "needs_review": needs_review,
        },
    })

    if output_dir is not None:
        node_filename = re.sub(
            r"[^A-Za-z0-9_.-]+",
            "_",
            str(node["id"]),
        )
        save_execution_log(
            result,
            output_dir,
            request_id,
            filename=f"{node_filename}.json",
        )

    return result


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
    original_query: str | None = None,
    parent_nodes: dict[str, dict] | None = None,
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
    messages = make_node_messages(node, parent_outputs, original_query=original_query, parent_nodes=parent_nodes,)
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

        attempt_id = (
            f"{base_id}-{len(attempts) + 1}"
            if purpose == "execution"
            else f"{base_id}-{purpose}-{len(attempts) + 1}"
        )
        outcome = execute_node(
            node,
            parent_outputs,
            run_tier,
            request_id=attempt_id,
            save=False,
            candidate_cache=candidate_cache,
            original_query=original_query,
            parent_nodes=parent_nodes,
        )
        execution_logs.extend(outcome.get("executions", []))
        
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
            
            # Retry a failed review once without regenerating the candidate.
            if review.get("review_status") == "error":
                retry_blocked_reason = None

                if len(execution_logs) + 1 > policy.max_model_calls:
                    retry_blocked_reason = "model_call_budget_exhausted"
                elif (
                    time.perf_counter() - executor_started
                    >= policy.max_wall_clock_s
                ):
                    retry_blocked_reason = "wall_clock_budget_exhausted"

                if retry_blocked_reason is not None:
                    budget_exhaustion_reason = retry_blocked_reason
                    decisions.append({
                        "action": "REVIEWER_RETRY_BLOCKED",
                        "tier": run_tier,
                        "reason": retry_blocked_reason,
                        "candidate_request_id": attempt_id,
                    })
                else:
                    decisions.append({
                        "action": "RETRY_REVIEWER",
                        "tier": run_tier,
                        "reason": "reviewer_error",
                        "retry_number": 1,
                        "candidate_request_id": attempt_id,
                    })
                    review = _invoke_supervisor(
                        active_supervisor,
                        node=node,
                        parent_outputs=parent_outputs,
                        result=outcome,
                        tier=run_tier,
                        request_id=f"{attempt_id}-supervision-retry-1",
                    )
                    execution_logs.extend(review.get("executions", []))
            
        else:
            review = _skipped_supervision(
                f"{attempt_id}-supervision",
                "Semantic review is skipped when model execution fails.",
            )
            review_required = False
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
    supervisor_confidence = retained_supervision.get("confidence")
    supervisor_verdict = retained_supervision.get("verdict")
    review_status = retained_supervision.get("review_status")
    
    if review_status == "completed" and supervisor_verdict == "pass":
        trigger_confidence = supervisor_confidence
        trigger_confidence_source = "supervisor"
    elif (
        not retained_review_required
        and review_status in {"skipped", "not_configured"}
        and supervisor_verdict is None
    ):
        trigger_confidence = candidate_confidence
        trigger_confidence_source = "candidate_self_reported"
    else:
        trigger_confidence = None
        trigger_confidence_source = None
    
    cross_check_allowed = (
        policy.cross_check
        and final_result.get("status") == "succeeded"
        and trigger_confidence is not None
        and trigger_confidence >= HIGH_CONFIDENCE_THRESHOLD
        and retained_tier != "ensemble"
        and supervisor_verdict not in {"fail", "uncertain"}
    )

    check_tier = (
        _next_tier(policy, retained_tier, escalation_count)
        if cross_check_allowed
        else None
    )
    
    if cross_check_allowed and check_tier is None:
        cross_check["resolution"] = "not_run_policy_limit"
    elif cross_check_allowed:
        check_result, check_supervision, check_review_required = run_candidate(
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
                "trigger_confidence": trigger_confidence,
                "trigger_confidence_source": trigger_confidence_source,
                "trigger_candidate_confidence": candidate_confidence,
                "trigger_supervisor_confidence": supervisor_confidence,
            })

            check_action, check_reason = _acceptance_decision(
                result=check_result,
                supervision=check_supervision,
                review_required=check_review_required,
            )

            check_eligible = (
                check_result.get("status") == "succeeded"
                and check_supervision.get("review_status")
                in {"completed", "skipped", "not_configured"}
                and check_supervision.get("verdict")
                not in {"fail", "uncertain"}
                and check_action == "ACCEPT"
            )
            
            if check_result.get("status") != "succeeded":
                cross_check["resolution"] = "unresolved_check_execution_failed"
            elif not check_eligible:
                cross_check["resolution"] = "unresolved_check_supervision_concern"
                cross_check["check_acceptance_reason"] = check_reason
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
                elif (
                    check_supervision.get("review_status") == "completed"
                    and check_supervision.get("verdict") == "pass"
                ):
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
                        followup_result, followup_supervision, followup_review_required = run_candidate(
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
                                    
                            followup_action, followup_reason = (
                                _acceptance_decision(
                                    result=followup_result,
                                    supervision=followup_supervision,
                                    review_required=followup_review_required,
                                )
                            )

                            followup_eligible = (
                                followup_result.get("status") == "succeeded"
                                and followup_supervision.get("review_status")
                                in {"completed", "skipped", "not_configured"}
                                and followup_supervision.get("verdict")
                                not in {"fail", "uncertain"}
                                and followup_action == "ACCEPT"
                            )

                            if not followup_eligible:
                                cross_check["resolution"] = (
                                    "unresolved_after_follow_up"
                                )
                                cross_check["follow_up_acceptance_reason"] = (
                                    followup_reason
                                )

                            else:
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

                                if (
                                    followup_supervision.get("review_status") == "completed"
                                    and followup_supervision.get("verdict") == "pass"
                                ):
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
                        cross_check["resolution"] = "unresolved_follow_up_policy_limit"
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
        cross_check["resolution"] in {
            "not_run_policy_limit",
            "not_run_budget_exhausted",
            "unresolved_check_execution_failed",
            "unresolved_check_supervision_concern",
            "unresolved_disagreement",
            "unresolved_after_follow_up",
            "unresolved_follow_up_policy_limit",
            "higher_tiers_agree_but_original_disagrees",
            "unresolved_comparison_failed",
        }
    )

    final_action, final_acceptance_reason = _acceptance_decision(
        result=final_result,
        supervision=retained_supervision,
        review_required=retained_review_required,
    )
    accepted = final_action == "ACCEPT"
    
    needs_review = (
        final_failed
        or not accepted
        or fallback_used
        or unresolved_supervisor_issue
        or reviewer_unavailable
        or cross_check_unresolved
    )

    review_reasons = []

    if budget_exhaustion_reason is not None:
        review_reasons.append(budget_exhaustion_reason)

    if cross_check_unresolved:
        review_reasons.append(cross_check["resolution"])

    if not accepted:
        review_reasons.append(final_acceptance_reason)
    
    feedback = _router_feedback_for_assigned_tier(
        attempts,
        assigned_tier=model_tier,
    )

    final_result.update({
        "request_id": base_id,
        "assigned_tier": model_tier,
        "final_attempt_tier": retained_tier,
        "router_feedback": feedback,
        "accepted": accepted,
        "acceptance_reason": final_acceptance_reason,
        "needs_review": needs_review,
        "review_reasons": review_reasons,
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
                "A later main-loop attempt failed; retained the latest successful candidate for review."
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
