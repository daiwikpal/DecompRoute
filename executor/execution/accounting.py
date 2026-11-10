"""Aggregate recorded model-call usage and latency."""

from __future__ import annotations

import math

def summarize_executions(executions: list[dict]) -> dict:
    """Aggregate actual model calls without treating missing usage as zero."""
    summary = {
        "model_call_count": len(executions),
    }

    for field in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "latency_s",
        "server_total_s",
    ):
        values = [record.get(field) for record in executions]

        #Keep each value only if it is an ordinary Python number, finite, and non-negative.
        known_values = [
            value
            for value in values
            if type(value) in (int, float)
            and math.isfinite(value)
            and value >= 0
        ]

        complete = len(known_values) == len(executions)
        known_sum = sum(known_values)

        summary[field] = {
            "total": known_sum if complete else None,
            "known_sum": known_sum,
            "calls_with_data": len(known_values),
            "calls_missing_data": len(executions) - len(known_values),
            "complete": complete,
        }

    return summary