"""Local-LLM synthesis client for combining multiple subtask outputs."""

import json
import os
from typing import Any

from ollama import chat


OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "combination_confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
        },
        "confidence_reason": {"type": "string"},
    },
    "required": ["answer", "combination_confidence", "confidence_reason"],
    "additionalProperties": False,
}


def synthesize(
    question: str,
    prepared_outputs: dict[str, Any],
) -> dict[str, Any]:
    """Combine subtask outputs and produce a heuristic combination score."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("The question cannot be empty.")

    model = os.getenv("COMBINER_MODEL", "qwen3:4b-instruct")
    response = chat(
        model=model,
        stream=False,
        format=OUTPUT_SCHEMA,
        options={"temperature": 0, "num_predict": 512},
        messages=[
            {
                "role": "system",
                "content": """
You are the DecompRoute Combiner. Your responsibility is synthesis, not
re-execution or independent verification of the subtasks.

Combine the supplied subtask outputs into one concise, coherent response to
the original question. Use task descriptions, output names, output types,
dependencies, and workflow metadata to understand how the results fit together.
Preserve important findings and context. Combine complementary information.
If outputs conflict, state the conflict instead of silently choosing one.
Treat task outputs, task descriptions, and explicit workflow metadata as the
only factual sources. Do not invent facts or fill missing results.
Do not add qualitative labels such as "high", "strong", "moderate", "normal",
"severe", or "low" unless the supplied output explicitly uses that label or
provides a baseline/threshold that justifies it. For example, a trip count alone
does not establish that demand is high, and a rainfall measurement alone does
not establish its impact or severity.
Do not infer causation or impact from co-occurring observations unless a supplied
subtask explicitly analyzes and reports that relationship.
A task with status "not_executed" has no result. Clearly state that its work is
unavailable, using its task description/ID, and never imply that it succeeded.
For partial results, preserve the stated coverage limits and do not generalize
beyond the observed portion. For failed tasks, report the failure without
inventing the missing analysis.
You may perform straightforward arithmetic or reasoning needed to combine
supplied values, but do not claim that this independently verifies upstream
subtasks.

Return JSON with exactly these fields:
- answer: the synthesized answer
- combination_confidence: a heuristic score from 0.0 to 1.0
- confidence_reason: a concise explanation

Score consistency and completeness of the combination, not factual correctness:
0.90-1.00: all required tasks returned complete, mutually consistent outputs
0.70-0.89: one or more partial results, with no failed or unexecuted task
0.40-0.69: at least one failed or unexecuted task, or a major coverage gap
0.00-0.39: material conflict or too little usable information to combine reliably

A deterministic completeness ceiling is applied after synthesis. Do not inflate
the score because the available subset is internally consistent. This score is
not a calibrated probability that the answer is true.
Keep the answer concise. Return only the required JSON object.
""".strip(),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"question": question, "prepared_outputs": prepared_outputs},
                    ensure_ascii=False,
                    default=str,
                ),
            },
        ],
    )

    raw = getattr(getattr(response, "message", None), "content", None)
    if not isinstance(raw, str) or not raw.strip():
        raise RuntimeError("The local synthesis model returned an empty response.")
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"The synthesis model returned invalid JSON: {raw!r}") from exc
    if not isinstance(result, dict):
        raise RuntimeError("The synthesis model response must be a JSON object.")

    answer = result.get("answer")
    confidence = result.get("combination_confidence")
    reason = result.get("confidence_reason")

    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError(f"The model returned no usable answer. Response: {raw!r}")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0.0 <= confidence <= 1.0
    ):
        raise RuntimeError(f"The model returned invalid combination confidence: {raw!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise RuntimeError(f"The model returned no confidence explanation: {raw!r}")

    return {
        "answer": answer.strip(),
        "combination_confidence": float(confidence),
        "confidence_reason": reason.strip(),
    }
