"""The Decomposer: query -> validated Plan, with per-call cost/latency logging.

Talks to any OpenAI-compatible endpoint, so the same code runs against Ollama
on a laptop or a vLLM server on PACE. Point it elsewhere with the
DECOMP_BASE_URL / DECOMP_MODEL environment variables or a DecomposerConfig.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from openai import OpenAI
from pydantic import ValidationError

from .dag import ImpactConfig, PlanError, build_plan, repair_draft, single_node_plan
from .prompts import build_messages
from .schema import Plan, PlanDraft


@dataclass
class DecomposerConfig:
    base_url: str = field(default_factory=lambda: os.environ.get("DECOMP_BASE_URL", "http://localhost:11434/v1"))
    model: str = field(default_factory=lambda: os.environ.get("DECOMP_MODEL", "qwen2.5:14b"))
    api_key: str = field(default_factory=lambda: os.environ.get("DECOMP_API_KEY", "ollama"))
    temperature: float = 0.0
    retry_temperature: float = 0.4
    max_tokens: int = 1024
    max_subtasks: int = 4
    max_attempts: int = 2
    timeout_s: float = 180.0
    impact: ImpactConfig = field(default_factory=ImpactConfig)


@dataclass
class CallLog:
    attempt: int
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    raw_output: str
    error: str | None = None


@dataclass
class DecompositionResult:
    plan: Plan
    calls: list[CallLog]
    repairs: list[str]

    @property
    def prompt_tokens(self) -> int:
        return sum(c.prompt_tokens for c in self.calls)

    @property
    def completion_tokens(self) -> int:
        return sum(c.completion_tokens for c in self.calls)

    @property
    def latency_s(self) -> float:
        return sum(c.latency_s for c in self.calls)


def _inline_refs(schema: dict) -> dict:
    """Inline $defs so grammar-based decoders that ignore $ref still constrain enums."""
    defs = schema.get("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(defs[node["$ref"].split("/")[-1]])
            return {k: resolve(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)


PLAN_SCHEMA = _inline_refs(PlanDraft.model_json_schema())


class Decomposer:
    def __init__(self, config: DecomposerConfig | None = None, client: OpenAI | None = None):
        self.config = config or DecomposerConfig()
        self.client = client or OpenAI(
            base_url=self.config.base_url,
            api_key=self.config.api_key,
            timeout=self.config.timeout_s,
        )

    def decompose(self, query: str) -> DecompositionResult:
        cfg = self.config
        messages = build_messages(query, cfg.max_subtasks)
        calls: list[CallLog] = []

        for attempt in range(1, cfg.max_attempts + 1):
            log = self._call(messages, attempt)
            calls.append(log)
            if log.error:
                continue
            try:
                draft = PlanDraft.model_validate_json(log.raw_output)
                draft, repairs = repair_draft(query, draft, cfg.max_subtasks)
                plan = build_plan(query, draft, cfg.impact)
                return DecompositionResult(plan=plan, calls=calls, repairs=repairs)
            except (ValidationError, PlanError) as e:
                log.error = f"{type(e).__name__}: {e}"

        return DecompositionResult(
            plan=single_node_plan(query, cfg.impact),
            calls=calls,
            repairs=["planner failed; fell back to single-node plan"],
        )

    def _call(self, messages: list[dict], attempt: int) -> CallLog:
        cfg = self.config
        start = time.perf_counter()
        try:
            resp = self.client.chat.completions.create(
                model=cfg.model,
                messages=messages,
                temperature=cfg.temperature if attempt == 1 else cfg.retry_temperature,
                max_tokens=cfg.max_tokens,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "plan", "schema": PLAN_SCHEMA},
                },
            )
        except Exception as e:  # network errors, timeouts, server-side failures
            return CallLog(attempt, cfg.model, 0, 0, time.perf_counter() - start, "", f"{type(e).__name__}: {e}")

        usage = resp.usage
        return CallLog(
            attempt=attempt,
            model=cfg.model,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=time.perf_counter() - start,
            raw_output=resp.choices[0].message.content or "",
        )
