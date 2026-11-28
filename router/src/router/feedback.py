"""Derive per-arm rewards from a workflow_result, incl. escalated tiers.

The executor only surfaces router_feedback for the router-assigned tier;
escalation/cross-check attempts that were supervised never feed back into
the bandit. rewards_from_workflow credits every reviewed tier (1.0 on a
conclusive pass, 0.0 on a conclusive fail — contract failures with
confidence None count as 0.0), deduped to the first conclusive review per
(subtask, tier). Uncertain/skipped/errored reviews yield no item.
"""
from __future__ import annotations

TIERS = ("small", "medium", "large")
_CREDITABLE_PURPOSES = {"execution", "cross_check"}


def _conclusive(feedback) -> tuple[float, float] | None:
    """(reward, confidence) if the review is conclusive, else None."""
    if not isinstance(feedback, dict):
        return None
    is_correct = feedback.get("is_correct")
    if type(is_correct) is not bool:
        return None
    confidence = feedback.get("confidence")
    if confidence is None:
        confidence = 0.0
    elif type(confidence) in (int, float) and 0.0 <= float(confidence) <= 1.0:
        confidence = float(confidence)
    else:
        return None
    return (1.0 if is_correct else 0.0), confidence


def rewards_from_workflow(decisions: dict, workflow_result: dict) -> list[dict]:
    """decisions: {sid: Decision}; returns [{sid, tier, reward, source, confidence}]."""
    node_results = (workflow_result or {}).get("node_results") or {}
    items: list[dict] = []
    for sid, node in node_results.items():
        if sid not in decisions:
            continue
        if (node or {}).get("execution_route") == "combiner":
            continue
        decision = decisions[sid]
        if getattr(decision, "forced", False):
            continue
        seen_tiers: set[str] = set()
        attempts = ((node.get("escalation") or {}).get("attempts")) or []
        for attempt in attempts:
            purpose = attempt.get("purpose")
            if purpose not in _CREDITABLE_PURPOSES:
                continue
            tier = attempt.get("tier")
            if tier not in TIERS or tier in seen_tiers:
                continue
            verdict = _conclusive(
                (attempt.get("supervision") or {}).get("router_feedback"))
            if verdict is None:
                continue
            reward, confidence = verdict
            seen_tiers.add(tier)
            if purpose == "cross_check":
                source = "cross_check"
            elif tier == decision.tier:
                source = "assigned"
            else:
                source = "escalated"
            items.append({"sid": sid, "tier": tier, "reward": reward,
                          "source": source, "confidence": confidence})
    return items
