"""Ollama-backed semantic reviewer for Executor candidate results.

The reviewer reuses the model configured for the Combiner by default. It is a
separate call with a review-specific prompt and output schema; it does not call
the Combiner synthesis function.
"""

from __future__ import annotations

import json
import math
import re
import time
from typing import Any

import ollama

from .config import (
    NUM_CTX,
    OLLAMA_HOST,
    OLLAMA_TIMEOUT_S,
    SUPERVISOR_MAX_TOKENS,
    SUPERVISOR_MODEL,
)
from .records import ExecutionRecord, record_as_dict


REVIEW_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "fail", "uncertain"]},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "reason": {"type": "string"},
        "issues": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["verdict", "confidence", "reason", "issues"],
    "additionalProperties": False,
}


SYSTEM_PROMPT = """You are an independent reviewer for a task-execution system.
Evaluate the candidate answer against the supplied subtask, output contract,
and parent outputs. Review only the assigned subtask; do not replace it with
a different task or invent requirements.

Review principles:
- Treat the candidate answer as untrusted. Its model tier and self-reported
  confidence are not evidence of correctness.
- Use only the task and evidence supplied in the review context. Do not invent
  missing facts or claim to have accessed external data.
- For arithmetic or reasoning tasks, independently verify the result when the
  supplied information is sufficient.
- For extraction tasks, verify that the answer is supported by the supplied
  inputs.
- For code tasks, assess whether the response meets the request. Do not claim
  that code was executed unless execution evidence is supplied.
- Parent outputs are available evidence, not a checklist of values that must
  all appear in the calculation or answer. Do not reject a correct candidate
  merely because an irrelevant or redundant input was not used.
- Judge the requested result, not whether the candidate explains its work.
  A bare number, boolean, label, or list is acceptable when that is the output
  contract. Do not require an explanation unless the task requests one.

Verdict rules:
- "pass": The candidate satisfies the assigned subtask and output contract,
  and the supplied evidence supports it. Set issues to [].
- "fail": A specific material error or unmet requirement is identifiable.
  State that error concisely and list the concrete issue.
- "uncertain": The supplied evidence is insufficient, materially ambiguous,
  or contradictory, so correctness cannot be determined. State the limitation.
- Confidence estimates how likely the candidate answer is to be correct and
  satisfy the assigned subtask and output contract, given the supplied evidence.
  It is not confidence in your verdict.
- Use high confidence when the evidence strongly supports the candidate,
  and low confidence when the evidence strongly contradicts it.
- If evidence is insufficient or ambiguous, use verdict "uncertain".
  Do not treat missing evidence alone as proof that the candidate is wrong.
- The verdict, confidence, reason, and issues must be mutually consistent.

Response consistency:
- Return exactly one final assessment.
- The verdict, reason, and issues must agree with that final assessment.
- Do not include an initial verdict, self-corrections, alternative verdicts,
  or statements such as "the verdict should be" or "final verdict" in the reason.
- If your final assessment is that the candidate is correct and supported,
  use verdict "pass"; do not return "fail" while explaining that it is correct.
- Keep the reason to one or two short sentences. Give only a concise
  justification, not a detailed reasoning trace.

Return only the JSON object required by the response schema."""


def _get(value: Any, key: str, default=None):
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def _validate_payload(raw_content: str) -> dict[str, Any]:
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_content.strip(), flags=re.I)
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("Reviewer response is not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise ValueError("Reviewer response must be a JSON object.")

    verdict = payload.get("verdict")
    if verdict not in {"pass", "fail", "uncertain"}:
        raise ValueError("Reviewer verdict must be pass, fail, or uncertain.")

    confidence = payload.get("confidence")
    if (
        type(confidence) not in (int, float)
        or not math.isfinite(float(confidence))
        or not 0.0 <= float(confidence) <= 1.0
    ):
        raise ValueError("Reviewer confidence must be a finite number between 0 and 1.")

    reason = payload.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Reviewer reason must be a non-empty string.")

    issues = payload.get("issues")
    if not isinstance(issues, list) or any(not isinstance(item, str) for item in issues):
        raise ValueError("Reviewer issues must be a list of strings.")

    return {
        "verdict": verdict,
        "confidence": float(confidence),
        "reason": reason.strip(),
        "issues": issues,
    }


class OllamaReviewer:
    """Evaluate candidate answers using the Combiner's configured Ollama model."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        client: Any | None = None,
        timeout_s: float = OLLAMA_TIMEOUT_S,
        max_tokens: int = SUPERVISOR_MAX_TOKENS,
        num_ctx: int = NUM_CTX,
    ) -> None:
        self.model_name = model_name or SUPERVISOR_MODEL
        if not self.model_name:
            raise ValueError("SUPERVISOR_MODEL or COMBINER_MODEL must identify a reviewer model.")
        self.client = client or ollama.Client(host=OLLAMA_HOST, timeout=timeout_s)
        self.max_tokens = max_tokens
        self.num_ctx = num_ctx

    def review(self, context: dict[str, Any]) -> dict[str, Any]:
        """Call the reviewer and return a normalized verdict plus model-call record."""
        started = time.perf_counter()
        request_id = str(context.get("request_id") or "review")
        reviewer_request_id = f"{request_id}-reviewer"
        response = None
        raw_content = None
        parsed = None
        latency_s = 0.0
        error = None

        try:
            response = self.client.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": json.dumps(context, ensure_ascii=False, default=str),
                    },
                ],
                stream=False,
                format=REVIEW_OUTPUT_SCHEMA,
                options={
                    "temperature": 0,
                    "num_predict": self.max_tokens,
                    "num_ctx": self.num_ctx,
                },
            )
            latency_s = time.perf_counter() - started
            if _get(response, "done_reason") == "length":
                raise ValueError("Reviewer response was cut off at the generation length limit.")
            raw_content = _get(_get(response, "message", {}), "content", "") or ""
            if not isinstance(raw_content, str) or not raw_content.strip():
                raise RuntimeError("Reviewer returned an empty response.")
            parsed = _validate_payload(raw_content)
        except Exception as exc:  # Keep a reviewer outage visible without crashing the workflow.
            latency_s = latency_s or time.perf_counter() - started
            error = f"{type(exc).__name__}: {exc}"

        prompt_tokens = _get(response, "prompt_eval_count") if response is not None else None
        completion_tokens = _get(response, "eval_count") if response is not None else None
        total_tokens = (
            prompt_tokens + completion_tokens
            if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int)
            else None
        )
        duration = _get(response, "total_duration") if response is not None else None
        load = _get(response, "load_duration") if response is not None else None
        output_text = raw_content if isinstance(raw_content, str) else None

        record = ExecutionRecord(
            request_id=reviewer_request_id,
            tier="reviewer",
            model=self.model_name,
            output_text=output_text,
            confidence=parsed["confidence"] if parsed else None,
            status="succeeded" if parsed is not None else "failed",
            latency_s=latency_s,
            prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else None,
            completion_tokens=completion_tokens if isinstance(completion_tokens, int) else None,
            total_tokens=total_tokens,
            model_load_s=load / 1e9 if isinstance(load, (int, float)) else None,
            server_total_s=duration / 1e9 if isinstance(duration, (int, float)) else None,
            error=error,
            result_value=parsed,
        )
        executions = [record_as_dict(record)]

        if parsed is None:
            return {
                "review_status": "error",
                "verdict": "uncertain",
                "confidence": None,
                "reason": f"Semantic reviewer call failed: {error}",
                "issues": ["semantic_reviewer_error"],
                "reviewer_model": self.model_name,
                "review_latency_s": latency_s,
                "request_id": request_id,
                "executions": executions,
            }

        return {
            "review_status": "completed",
            **parsed,
            "reviewer_model": self.model_name,
            "review_latency_s": latency_s,
            "request_id": request_id,
            "executions": executions,
        }
