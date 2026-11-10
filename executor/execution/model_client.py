"""Ollama calls and model-response validation."""

from __future__ import annotations

import json
import math
import re
import time
from typing import Any

import ollama

from .config import MODEL_BY_TIER, OLLAMA_HOST, OLLAMA_TIMEOUT_S, TEMPERATURE, MAX_TOKENS, NUM_CTX
from .records import ExecutionRecord

#client object configured to communicate with Ollama.
_CLIENT = ollama.Client(host=OLLAMA_HOST, timeout=OLLAMA_TIMEOUT_S,)

#Read a named field whether the response is a dictionary or an object with attributes.
def _get(response: Any, key: str, default=None):
    return response.get(key, default) if isinstance(response, dict) else getattr(response, key, default)

#After output generation: check the response actually received.
def _decode_answer(content: str, output_type: str) -> tuple[str, float, Any]:
    """Parse the response and validate result against the node's output type."""
    candidate = content.strip()
    
    #defensive cleanup in case model uses markdown fenses.
    candidate = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        candidate,
        flags=re.I,
    )

    #Parse JSON values into corresponding Python values
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError("Model response is not valid JSON.") from exc

    if not isinstance(parsed, dict) or "result" not in parsed:
        raise ValueError("Model response must be an object containing 'result'.")

    answer = parsed["result"]

    if output_type == "number":
        valid = (
            type(answer) is int
            or (type(answer) is float and math.isfinite(answer))
        )
    elif output_type in ("text", "label", "code"):
        valid = isinstance(answer, str)
    elif output_type == "list":
        valid = isinstance(answer, list)
    elif output_type == "boolean":
        valid = type(answer) is bool
    else:
        raise ValueError(f"Unsupported output_type: {output_type!r}")

    if not valid:
        raise ValueError(
            f"Output type mismatch: expected {output_type!r}, "
            f"got {type(answer).__name__}."
        )

    raw_confidence = parsed.get("confidence")

    if type(raw_confidence) not in (int, float):
        raise ValueError(
            "Confidence must be a JSON number between 0 and 1."
        )

    if not 0.0 <= raw_confidence <= 1.0:
        raise ValueError(
            "Confidence must be between 0 and 1."
        )

    confidence = float(raw_confidence)

    output_text = (
        answer
        if isinstance(answer, str)
        else json.dumps(answer, ensure_ascii=False)
    )

    return output_text, confidence, answer

#Before output generation: specify the required response structure.
def _response_schema(output_type: str) -> dict:
    """Ask Ollama to constrain the result envelope to the requested type."""
    result_type = {
        "number": "number",
        "text": "string",
        "label": "string",
        "code": "string",
        "list": "array",
        "boolean": "boolean",
    }.get(output_type)
    if result_type is None:
        raise ValueError(f"Unsupported output_type: {output_type!r}")

    return {
        "type": "object",
        "properties": {
            "result": {"type": result_type},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["result", "confidence"],
        "additionalProperties": False,
    }


def call_model(tier: str, messages: list[dict[str, str]], *, output_type: str, request_id: str | None = None,
               temperature: float = TEMPERATURE, max_tokens: int = MAX_TOKENS, num_ctx: int = NUM_CTX) -> ExecutionRecord:
    if tier not in MODEL_BY_TIER:
        raise ValueError(f"Unknown tier {tier!r}; choose {tuple(MODEL_BY_TIER)}.")
    if not messages:
        raise ValueError("messages must contain at least one message")
    response_schema = _response_schema(output_type)
    model = MODEL_BY_TIER[tier]
    request_latency_s = None
    started = time.perf_counter()
    
    try:                                           #Stream = False requests complete response instead of streams.
        response = _CLIENT.chat(model=model, messages=messages, stream=False, #think=False, 
                                format=response_schema, options={ "temperature": temperature,
                                          "num_predict": max_tokens,
                                          "num_ctx": num_ctx})
        
        request_latency_s = time.perf_counter() - started
        
        done_reason = _get(response, "done_reason")
        if done_reason == "length":
            raise ValueError("Model response was cut off at a generation length limit.")
    
        content = _get(_get(response, "message", {}), "content", "") or ""
        answer, confidence, result_value = _decode_answer(content, output_type)
        prompt_tokens, completion_tokens = _get(response, "prompt_eval_count"), _get(response, "eval_count")
        total = prompt_tokens + completion_tokens if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int) else None
        #load: measures model loading; duration: server’s total response-generation duration
        duration, load = _get(response, "total_duration"), _get(response, "load_duration")
        return ExecutionRecord(request_id, tier, model, answer, confidence,
                               "succeeded" if answer.strip() else "failed", request_latency_s,
                               prompt_tokens, completion_tokens, total,
                               load / 1e9 if isinstance(load, (int, float)) else None,
                               duration / 1e9 if isinstance(duration, (int, float)) else None,
                               None if answer.strip() else "Model returned an empty response.",
                               result_value=result_value)
    except Exception as exc:
        return ExecutionRecord(request_id, 
                               tier, 
                               model, 
                               None, 
                               None, 
                               "failed", 
                               request_latency_s if request_latency_s is not None else time.perf_counter() - started,
                               error=f"{type(exc).__name__}: {exc}")
