"""Weighted-confidence voting over candidate answers."""

from __future__ import annotations

from dataclasses import asdict

from .agreement import _exact_groups, _semantic_text_groups
from .config import TIER_WEIGHTS
from .records import ExecutionRecord

def _vote(
    records: list[ExecutionRecord],
    output_type: str,
    node_messages: list[dict[str, str]],
    *,
    request_id: str | None = None,
) -> tuple[ExecutionRecord, list[dict], dict]:
    """Group equivalent answers, then apply weighted-confidence voting."""
    successful = [
        record
        for record in records
        if record.status == "succeeded"
    ]

    if not successful:
        raise RuntimeError("Every ensemble model call failed.")

    groups = _exact_groups(successful, output_type)

    grouping_info = {
        "method": "deterministic",
        "fallback_reason": None,
        "execution": None,
    }

    # Only invoke semantic grouping when text answers disagree.
    if output_type == "text" and len(groups) > 1:
        groups, judge_record, fallback_reason = _semantic_text_groups(
            successful,
            node_messages,
            request_id=request_id,
        )

        grouping_info = {
            "method": (
                "semantic"
                if fallback_reason is None
                else "exact_fallback"
            ),
            "fallback_reason": fallback_reason,
            "execution": asdict(judge_record),
        }

    def weighted_support(record: ExecutionRecord) -> float:
        confidence = (
            record.confidence
            if record.confidence is not None
            else 0.0
        )
        return TIER_WEIGHTS[record.tier] * confidence

    candidates = []

    for group_id, group in enumerate(groups):
        support = sum(weighted_support(record) for record in group)

        #choose one representative from the group.
        representative = max(
            group,
            key=lambda record: (
                weighted_support(record),
                TIER_WEIGHTS[record.tier],
            ),
        )

        candidates.append({
            "group_id": group_id,
            "support": support,
            "representative": representative,
            "members": group,
        })

    # Tie-break: stronger individual support, then higher-tier model.
    winning_group = max(
        candidates,
        key=lambda candidate: (
            candidate["support"],
            weighted_support(candidate["representative"]),
            TIER_WEIGHTS[candidate["representative"].tier],
        ),
    )

    winner = winning_group["representative"]

    total_support = sum(
        candidate["support"]
        for candidate in candidates)

    grouping_info["vote_summary"] = {
        "winning_support": winning_group["support"],
        "total_support": total_support,
        "support_fraction": (
            winning_group["support"] / total_support
            if total_support > 0
            else None
        ),
        "agreement_count": len(winning_group["members"]),
        "successful_model_count": len(successful),
    }

    group_by_tier = {
        record.tier: candidate
        for candidate in candidates
        for record in candidate["members"]
    }

    details = []

    for record in records:
        candidate = group_by_tier.get(record.tier)

        details.append({
            "tier": record.tier,
            "status": record.status,
            "confidence": record.confidence,
            "weight": TIER_WEIGHTS[record.tier],
            "weighted_support": (
                weighted_support(record)
                if candidate is not None
                else 0.0
            ),
            "group_id": (
                candidate["group_id"]
                if candidate is not None
                else None
            ),
            "group_support": (
                candidate["support"]
                if candidate is not None
                else 0.0
            ),
            "in_winning_group": (
                candidate is not None
                and candidate["group_id"] == winning_group["group_id"]
            ),
            "selected_output": record is winner,
        })

    return winner, details, grouping_info
