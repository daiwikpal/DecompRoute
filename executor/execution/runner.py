"""Execute a subtask at one tier or through ensemble voting."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .accounting import summarize_executions
from .config import MODEL_BY_TIER, TIERS, TEMPERATURE, MAX_TOKENS, NUM_CTX
from .ensemble import _vote
from .model_client import call_model
from .persistence import save_execution_log
from .prompts import make_node_messages
from .records import ExecutionRecord

def execute_node(
    node: dict,
    parent_outputs: dict,
    model_tier: str,
    *,
    request_id: str | None = None,
    output_dir: str | Path = "execution_outputs",
    save: bool = True,
    candidate_cache: dict[tuple, ExecutionRecord] | None = None,
    original_query: str | None = None,
    parent_nodes: dict[str, dict] | None = None,
) -> dict:
    """Execute a node; ensemble reuses eligible successful model records."""
    node_id = node.get("id") if isinstance(node, dict) else None
    messages = make_node_messages(node, parent_outputs, original_query=original_query, parent_nodes=parent_nodes,)
    node["query_context"] = original_query
    effective_id = request_id or node_id
    
    # These match the defaults currently used by every candidate call below.
    temperature = TEMPERATURE
    max_tokens = MAX_TOKENS
    num_ctx = NUM_CTX

    def candidate_key(tier: str) -> tuple:
        return (
            tier,
            MODEL_BY_TIER[tier],
            node["output_type"],
            json.dumps(messages, sort_keys=True, ensure_ascii=False),
            temperature,
            max_tokens,
            num_ctx,
        )

    def generate_candidate(tier: str) -> ExecutionRecord:
        record = call_model(
            tier,
            messages,
            output_type=node["output_type"],
            request_id=effective_id,
            temperature=temperature,
            max_tokens=max_tokens,
            num_ctx=num_ctx,
        )

        if candidate_cache is not None and record.status == "succeeded":
            candidate_cache[candidate_key(tier)] = record

        return record
    
    if model_tier == "ensemble":
        records = []
        fresh_records = []
        candidate_sources = []

        for member_tier in TIERS:
            cached_record = (
                candidate_cache.get(candidate_key(member_tier))
                if candidate_cache is not None
                else None
            )

            reused = (
                cached_record is not None
                and cached_record.status == "succeeded"
            )

            if reused:
                record = cached_record
            else:
                record = generate_candidate(member_tier)
                fresh_records.append(record)

            records.append(record)

            candidate_sources.append({
                "tier": member_tier,
                "model": record.model,
                "status": record.status,
                "reused": reused,
                "source_request_id": record.request_id,
            })

        successful = [
            record
            for record in records
            if record.status == "succeeded"
        ]
        
        if successful:
            winner, vote, grouping_info = _vote(
                records,
                node["output_type"],
                messages,
                request_id=effective_id,
            )

            execution_logs = [
                asdict(record)
                for record in fresh_records
            ]

            # Include the extra grouping call in execution accounting.
            if grouping_info["execution"] is not None:
                execution_logs.append({
                    **grouping_info["execution"],
                    "purpose": "semantic_grouping",
                })

            result = {
                "node_id": node_id,
                "subtask": node,
                "assigned_tier": "ensemble",
                "ensemble_candidates": candidate_sources,
                "ensemble_reused_models": sum(
                    source["reused"]
                    for source in candidate_sources
                ),
                "ensemble_fresh_model_calls": len(fresh_records),
                "status": "succeeded",
                "result": winner.result_value,
                "confidence": winner.confidence,
                "selected_model_confidence": winner.confidence,
                "ensemble_support": grouping_info["vote_summary"],
                "selected_model_tier": winner.tier,
                "ensemble_degraded": len(successful) < len(TIERS),
                "ensemble_successful_models": len(successful),
                "ensemble_expected_models": len(TIERS),
                "ensemble_failed_tiers": [
                    record.tier
                    for record in records
                    if record.status != "succeeded"
                ],
                "ensemble_vote": vote,
                "semantic_grouping": {
                    "method": grouping_info["method"],
                    "fallback_reason": grouping_info["fallback_reason"],
                },
                "executions": execution_logs,
            }
        else:
            # Ensemble: all three candidate calls failed.
            result = {
                "node_id": node_id,
                "subtask": node,
                "assigned_tier": "ensemble",
                "ensemble_candidates": candidate_sources,
                "ensemble_reused_models": sum(
                    source["reused"]
                    for source in candidate_sources
                ),
                "ensemble_fresh_model_calls": len(fresh_records),
                "status": "failed",
                "result": None,
                "confidence": None,
                "selected_model_tier": None,
                "ensemble_degraded": True,
                "ensemble_successful_models": 0,
                "ensemble_expected_models": len(TIERS),
                "ensemble_failed_tiers": [
                    record.tier for record in records
                ],
                "ensemble_vote": [],
                "executions": [asdict(r) for r in fresh_records],
            }
    else:
        # Always execute ordinary attempts; cache successful candidates
        # so a later ensemble can reuse them.
        record = generate_candidate(model_tier)

        result = {
            "node_id": node_id,
            "subtask": node,
            "assigned_tier": model_tier,
            "status": record.status,
            "result": record.result_value,
            "confidence": record.confidence,
            "selected_model_tier": (model_tier if record.status == "succeeded" else None),
            "executions": [asdict(record)],
        }
        
    result["accounting"] = summarize_executions(result["executions"])
    
    if save:
        save_execution_log(result, output_dir, str(effective_id),)

    return result

