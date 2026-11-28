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
# parallel branches joined by a final step, multiple choice (the letter is picked
# last), and two tasks that must stay whole.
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
        "Which film was released first, Jaws or Alien?",
        [
            _st("s1", "In what year was the film Jaws released?", "lookup", "jaws_year", "number", [], 1),
            _st("s2", "In what year was the film Alien released?", "lookup", "alien_year", "number", [], 1),
            _st("s3", "Jaws was released in {jaws_year} and Alien in {alien_year}. Which film was released first, Jaws or Alien?",
                "reasoning", "answer", "label", ["s1", "s2"], 1),
        ],
    ),
    (
        "The price of a good rises from $10 to $12 and the quantity demanded falls from 100 to 80 units. "
        "Using the midpoint method, what is the absolute price elasticity of demand?\n\n"
        "A. 0.82\nB. 1.22\nC. 1.50\nD. 2.00",
        [
            _st("s1", "Quantity demanded falls from 100 to 80 units. Using the midpoint method, what is the percentage change in quantity?",
                "arithmetic", "quantity_change", "number", [], 2),
            _st("s2", "The price rises from $10 to $12. Using the midpoint method, what is the percentage change in price?",
                "arithmetic", "price_change", "number", [], 2),
            _st("s3", "The percentage change in quantity is {quantity_change} and in price is {price_change}. "
                      "The absolute price elasticity of demand is the size of the quantity change divided by the price change. "
                      "Which option is closest? A. 0.82  B. 1.22  C. 1.50  D. 2.00. Answer with the letter.",
                "reasoning", "answer", "label", ["s1", "s2"], 2),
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
2. Otherwise use at most {max_subtasks} subtasks. Each subtask must be a real step of work: do not add subtasks that only restate a given value, copy text or reformat an earlier result.
3. Refer to an earlier result by writing its output_name in braces, e.g. {{mohamed_age}}, and list that subtask in depends_on.
4. Subtasks that do not need each other's results must not depend on each other, so they can run in parallel.
5. For a multiple-choice question, earlier subtasks work out the facts or values; only the LAST subtask compares them with the options and answers with the letter. Copy every option into that last subtask.
6. The model solving a subtask does NOT see the original question. Copy every number, name, option and piece of text it needs into its description.
7. The LAST subtask must produce the final answer to the original question, and every other subtask must feed into it directly or indirectly.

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
