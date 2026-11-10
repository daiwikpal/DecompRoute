"""Execution record structure and serialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

@dataclass
class ExecutionRecord:
    request_id: str | None
    tier: str
    model: str
    output_text: str | None
    confidence: float | None
    status: str
    latency_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    model_load_s: float | None = None
    server_total_s: float | None = None
    error: str | None = None
    result_value: Any = None

def record_as_dict(record: ExecutionRecord) -> dict:
    """Convert one model call to a JSON-serializable dictionary."""
    return asdict(record)
