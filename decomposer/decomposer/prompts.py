"""Planner prompt and few-shot examples.

Kept short on purpose: Ollama truncates silently past the model's context window
(often 4096 tokens by default), and small models follow short rule lists better.
"""
from __future__ import annotations

import json


def _st(id, description, task_type, output_name, output_type, depends_on, complexity):
    return {
        "id": id,
        "description": description,
        "task_type": task_type,
        "output_name": output_name,
        "output_type": output_type,
        "depends_on": depends_on,
        "complexity": complexity,
    }


# (question, plan) pairs. Cover: a dependency chain, multi-hop lookup,
# parallel branches joined by a final step, and two tasks that must stay whole.
FEW_SHOT = [
    (
        "Four years ago, Kody was only half as old as Mohamed. If Mohamed is currently twice 30 years old, how old is Kody?",
        [
            _st("s1", "Mohamed is currently twice 30 years old. What is Mohamed's current age?",
                "arithmetic", "mohamed_age", "number", [], 1),
            _st("s2", "Mohamed is {mohamed_age} years old now. Four years ago Kody was half as old as Mohamed was then. How old was Kody four years ago?",
                "arithmetic", "kody_age_4_years_ago", "number", ["s1"], 2),
            _st("s3", "Kody was {kody_age_4_years_ago} years old four years ago. How old is Kody now?",
                "arithmetic", "kody_age", "number", ["s2"], 1),
        ],
    ),
    (
        "Who is the spouse of the director of the film Titanic (1997)?",
        [
            _st("s1", "Who directed the 1997 film Titanic?", "lookup", "director", "text", [], 1),
            _st("s2", "Who is the spouse of {director}?", "lookup", "spouse", "text", ["s1"], 2),
        ],
    ),
    (
        "Which has a larger population, Canada or Australia?",
        [
            _st("s1", "What is the population of Canada?", "lookup", "canada_population", "number", [], 1),
            _st("s2", "What is the population of Australia?", "lookup", "australia_population", "number", [], 1),
            _st("s3", "Canada has {canada_population} people and Australia has {australia_population}. Which country has the larger population, Canada or Australia?",
                "reasoning", "answer", "label", ["s1", "s2"], 1),
        ],
    ),
    (
        "Classify the sentiment of this review as positive or negative: \"A gorgeous, witty, seductive movie.\"",
        [
            _st("s1", "Classify the sentiment of this review as positive or negative: \"A gorgeous, witty, seductive movie.\"",
                "classification", "sentiment", "label", [], 1),
        ],
    ),
    (
        "def add(x: int, y: int) -> int:\n    \"\"\"Add two numbers x and y.\"\"\"\n",
        [
            _st("s1", "Complete the Python function add(x, y) that returns the sum of two integers.",
                "code", "solution", "code", [], 1),
        ],
    ),
]


SYSTEM_PROMPT = """You are the planner in a system that splits a question into subtasks. Each subtask is answered by a separate model, possibly a small one. You only plan; never answer the question.

Return JSON: {{"subtasks": [...]}}. Each subtask has:
- id: "s1", "s2", ... in order
- description: the instruction for that subtask
- task_type: one of lookup, extraction, arithmetic, reasoning, code, classification, synthesis
- output_name: snake_case name for its result
- output_type: one of number, text, list, boolean, code, label
- depends_on: ids of earlier subtasks whose results it needs ([] if none)
- complexity: 1 (trivial) to 5 (expert-level)

Rules:
1. If the question is already a single step (one fact, one classification, one function to write), return exactly ONE subtask.
2. Otherwise use at most {max_subtasks} subtasks. Each should be one small step.
3. The model solving a subtask does NOT see the original question. Copy every number, name, option and piece of text it needs into its description.
4. Refer to an earlier result by writing its output_name in braces, e.g. {{mohamed_age}}, and list that subtask in depends_on.
5. Subtasks that do not need each other's results must not depend on each other, so they can run in parallel.
6. The LAST subtask must produce the final answer to the original question, and every other subtask must feed into it directly or indirectly.

Examples:
{examples}"""


def _format_examples() -> str:
    blocks = []
    for question, subtasks in FEW_SHOT:
        blocks.append(f"Question: {question}\nPlan: {json.dumps({'subtasks': subtasks})}")
    return "\n\n".join(blocks)


def build_messages(query: str, max_subtasks: int) -> list[dict]:
    system = SYSTEM_PROMPT.format(max_subtasks=max_subtasks, examples=_format_examples())
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Question: {query}\nPlan:"},
    ]
