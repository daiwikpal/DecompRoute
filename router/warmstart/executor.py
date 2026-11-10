"""Makeshift subtask executor: runs a decomposer Plan node by node on Ollama.

This stands in for the team's multi-tier executor until that exists. It follows
the decomposer's contract: a subtask sees its description (with `{output_name}`
references filled in) plus its parents' results, never the original query. The
one exception is the terminal node: it also gets the original question and the
answer-format hint, so the final answer can be scored (e.g. MMLU-Pro needs the
option letters, which plans often drop).

Every response must end with `ANSWER: <answer>`. Only that extracted answer is
passed to child subtasks and scored; the full text is kept for inspection.

Calls go to Ollama's native /api/chat with thinking off (`think: false`), so
Qwen3 answers directly. Responses are cached in SQLite by (model, messages,
options), so reruns and repeated prompts cost nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass

import httpx
import networkx as nx

from .build_pool import last_boxed

MODEL_BY_TIER = {
    "small": os.getenv("OLLAMA_SMALL_MODEL", "qwen3:4b-q4_K_M"),
    "medium": os.getenv("OLLAMA_MEDIUM_MODEL", "qwen3:14b-q4_K_M"),
    "large": os.getenv("OLLAMA_LARGE_MODEL", "qwen3:32b-q4_K_M"),
}
TIERS = ("small", "medium", "large")  # cheapest first

SYSTEM_PROMPT = (
    "Solve the task below. If results of earlier steps are given, use them. "
    "Keep any working brief, then end with one final line of the form\n"
    "ANSWER: <answer>\n"
)
STEP_HINT = "After ANSWER: give only the result of this task."
FORMAT_HINTS = {
    "mc": "This is a multiple-choice question: after ANSWER: give only the letter of the correct option.",
    "numeric": "After ANSWER: give only the final number, without units.",
    "math": "After ANSWER: give only the final result as a LaTeX expression, without $ signs or words.",
    "qa": "After ANSWER: give only the short answer (a name, date, number or phrase), not a sentence.",
}
MAX_PASSED_CHARS = 1000

_ANSWER_LINE = re.compile(r"^[\s*#>_-]*answer[\s*_]*:[\s*_]*(.*)$", re.I | re.M)
_THINK = re.compile(r"<think>.*?</think>", re.S)


@dataclass(frozen=True)
class GenSettings:
    temperature: float = 0.0
    max_tokens: int = 1024
    seed: int = 0
    think: bool = False

    def ollama_options(self) -> dict:
        return {"temperature": self.temperature, "num_predict": self.max_tokens, "seed": self.seed}


@dataclass
class Call:
    tier: str
    model: str
    output: str
    answer: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    prefill_s: float
    decode_s: float
    truncated: bool
    cached: bool = False

    def to_dict(self, with_output: bool = True) -> dict:
        d = asdict(self)
        if not with_output:
            d.pop("output")
        return d


# ---------------------------------------------------------------- prompts / parsing


def step_messages(description: str, inputs: list[tuple[str, str]], query: str | None = None,
                  scorer: str | None = None) -> list[dict]:
    """Chat messages for one subtask.

    inputs: (output_name, value) per parent, in depends_on order.
    query / scorer: set for the terminal node (and the direct, whole-query call).
    A single-node plan's description is the query itself, so its prompt equals
    the direct call's prompt and the two share a cache entry.
    """
    for name, value in inputs:
        description = description.replace("{" + name + "}", value)
    parts = []
    if query is not None and query.strip() != description.strip():
        parts.append(f"Original question:\n{query.strip()}")
    if inputs:
        parts.append("Results of earlier steps:\n" + "\n".join(f"- {name}: {value}" for name, value in inputs))
    parts.append(f"Your task:\n{description.strip()}" if parts else description.strip())
    system = SYSTEM_PROMPT + (FORMAT_HINTS[scorer] if scorer else STEP_HINT)
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(parts)}]


def extract_answer(text: str) -> str:
    """Text after the last `ANSWER:`; else the last \\boxed{}; else the last non-empty line."""
    text = _THINK.sub("", text).strip()
    matches = list(_ANSWER_LINE.finditer(text))
    if matches:
        m = matches[-1]
        answer = m.group(1).strip()
        if not answer:  # "ANSWER:" alone on its line, value on the next one
            answer = text[m.end():].strip().split("\n", 1)[0]
        return answer.strip().strip("*_`").strip()[:MAX_PASSED_CHARS]
    boxed = last_boxed(text)
    if boxed:
        return boxed[:MAX_PASSED_CHARS]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return (lines[-1] if lines else "")[:MAX_PASSED_CHARS]


# ---------------------------------------------------------------- cache / client


class CallCache:
    """SQLite cache of raw responses, shared by all worker threads."""

    def __init__(self, path):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, value TEXT)")
        self._db.commit()

    @staticmethod
    def key(model: str, messages: list[dict], gen: GenSettings) -> str:
        blob = json.dumps([model, messages, asdict(gen)], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, key: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM calls WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO calls VALUES (?, ?)", (key, json.dumps(value)))
            self._db.commit()


class OllamaChat:
    """Callable (tier, messages) -> Call against one Ollama server per tier."""

    def __init__(self, endpoints: dict[str, str], models: dict[str, str] | None = None,
                 gen: GenSettings = GenSettings(), cache: CallCache | None = None,
                 timeout_s: float = 600.0, retries: int = 3):
        self.endpoints = {t: url.rstrip("/") for t, url in endpoints.items()}
        self.models = models or MODEL_BY_TIER
        self.gen, self.cache, self.retries = gen, cache, retries
        self.http = httpx.Client(timeout=timeout_s)

    def __call__(self, tier: str, messages: list[dict]) -> Call:
        model = self.models[tier]
        key = CallCache.key(model, messages, self.gen)
        if self.cache and (hit := self.cache.get(key)):
            return Call(**{**hit, "tier": tier, "cached": True})
        call = self._request(tier, model, messages)
        if self.cache:
            self.cache.put(key, call.to_dict())
        return call

    def _request(self, tier: str, model: str, messages: list[dict]) -> Call:
        body = {"model": model, "messages": messages, "stream": False, "think": self.gen.think,
                "options": self.gen.ollama_options(), "keep_alive": -1}
        for attempt in range(self.retries):
            start = time.perf_counter()
            try:
                r = self.http.post(f"{self.endpoints[tier]}/api/chat", json=body)
                r.raise_for_status()
                data = r.json()
                break
            except (httpx.HTTPError, ValueError):
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt * 5)
        text = data["message"].get("content") or ""
        return Call(
            tier=tier,
            model=model,
            output=text,
            answer=extract_answer(text),
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            latency_s=round(time.perf_counter() - start, 3),
            prefill_s=round(data.get("prompt_eval_duration", 0) / 1e9, 3),
            decode_s=round(data.get("eval_duration", 0) / 1e9, 3),
            truncated=data.get("done_reason") == "length",
        )

    def model_digests(self) -> dict[str, str]:
        """Digest of each tier's model, as reported by its server (for the run metadata)."""
        out = {}
        for tier, url in self.endpoints.items():
            tags = self.http.get(f"{url}/api/tags").json().get("models", [])
            out[tier] = next((m["digest"] for m in tags if m["name"] == self.models[tier]), None)
        return out


# ---------------------------------------------------------------- plan execution


def plan_graph(plan: dict) -> nx.DiGraph:
    G = nx.DiGraph()
    for s in plan["subtasks"]:
        G.add_node(s["id"])
        G.add_edges_from((p, s["id"]) for p in s["depends_on"])
    return G


def execute_plan(plan: dict, chat, assign: dict[str, str], scorer: str,
                 fixed: dict[str, Call] | None = None) -> dict[str, Call]:
    """Run every subtask in topological order on its assigned tier.

    fixed: results to reuse instead of calling (e.g. reference outputs of nodes
    that don't depend on a swapped node).
    """
    by_id = {s["id"]: s for s in plan["subtasks"]}
    results = dict(fixed or {})
    for sid in nx.topological_sort(plan_graph(plan)):
        if sid in results:
            continue
        s = by_id[sid]
        inputs = [(by_id[p]["output_name"], results[p].answer) for p in s["depends_on"]]
        terminal = sid == plan["terminal_id"]
        messages = step_messages(s["description"], inputs,
                                 query=plan["query"] if terminal else None,
                                 scorer=scorer if terminal else None)
        results[sid] = chat(assign[sid], messages)
    return results


def direct_messages(query: str, scorer: str) -> list[dict]:
    """The whole question as one call (query-level baseline)."""
    return step_messages(query, [], query=query, scorer=scorer)
