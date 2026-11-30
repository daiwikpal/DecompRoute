"""Swap-run backend on the real executor (execution/*), no supervisor.

Mirrors execute_workflow's per-node logic (execute_one_node) so each label
reflects exactly the pinned tier: resolved input contracts with parent
results, is_terminal + FORMAT_HINTS[scorer] on the terminal node, the
original query plus labelled parent nodes passed to make_node_messages for
every node (query_context_mode "all"), then execution.model_client.call_model
with the executor's generation config — the non-ensemble branch of
runner.execute_node. No supervisor, no escalation, no combiner.

Responses are cached in the same SQLite style as the legacy backend
(warmstart.executor.CallCache); the key is (model, output_type, messages,
temperature, max_tokens, num_ctx) — the same fields runner.execute_node uses
for its candidate cache.

Per-call record fields: tier, model, output, answer, result_value, confidence,
status, prompt_tokens, completion_tokens, latency_s, model_load_s,
server_total_s, cached. A node whose parent failed is skipped, not called.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Any, Callable

import networkx as nx

from execution.config import MAX_TOKENS, MODEL_BY_TIER, NUM_CTX, TEMPERATURE
from execution.model_client import call_model as _call_model
from execution.prompts import FORMAT_HINTS, make_node_messages
from execution.records import ExecutionRecord

from .executor import CallCache, plan_graph

# Direct-baseline output_type per scorer (the terminal hint still comes from
# FORMAT_HINTS). "number" constrains gsm8k-style answers; math stays "text"
# because LaTeX results aren't numbers.
DIRECT_OUTPUT_TYPE = {"mc": "label", "numeric": "number", "math": "text", "qa": "text"}

GEN = {"temperature": TEMPERATURE, "max_tokens": MAX_TOKENS, "num_ctx": NUM_CTX}


def cache_key(model: str, output_type: str, messages: list[dict]) -> str:
    blob = json.dumps([model, output_type, messages, GEN], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def record_to_call(rec: ExecutionRecord, cached: bool = False) -> dict:
    d = asdict(rec)
    return {
        "tier": d["tier"],
        "model": d["model"],
        "output": d["output_text"],
        "answer": d["output_text"],
        "result_value": d["result_value"],
        "confidence": d["confidence"],
        "status": d["status"],
        "prompt_tokens": d["prompt_tokens"] or 0,
        "completion_tokens": d["completion_tokens"] or 0,
        "latency_s": d["latency_s"] or 0.0,
        "model_load_s": d["model_load_s"],
        "server_total_s": d["server_total_s"],
        "error": d["error"],
        "cached": cached,
    }


def skipped_call(sid: str, reason: str) -> dict:
    return {"tier": None, "model": None, "output": None, "answer": None, "result_value": None,
            "confidence": None, "status": "skipped", "prompt_tokens": 0, "completion_tokens": 0,
            "latency_s": 0.0, "model_load_s": None, "server_total_s": None,
            "error": reason, "cached": True}


class RealChat:
    """call_model with a CallCache. Callable as backend(tier, messages, output_type)."""

    def __init__(self, cache: CallCache | None = None, call: Callable[..., ExecutionRecord] = _call_model,
                 gen: dict | None = None):
        self.cache, self.call = cache, call
        self.gen = dict(GEN) | dict(gen or {})

    def __call__(self, tier: str, messages: list[dict], output_type: str) -> dict:
        model = MODEL_BY_TIER[tier]
        key = cache_key(model, output_type, messages)
        if self.gen != GEN:  # non-default gen settings get their own namespace
            key = hashlib.sha256((key + json.dumps(self.gen, sort_keys=True)).encode()).hexdigest()
        if self.cache and (hit := self.cache.get(key)):
            return {**hit, "cached": True}
        rec = self.call(tier, messages, output_type=output_type, **self.gen)
        d = record_to_call(rec)
        if self.cache and d["status"] == "succeeded":
            self.cache.put(key, d)
        return d


# ---------------------------------------------------------------- plan execution


def _node_for_execution(node: dict, outputs: dict, terminal_id: str, scorer: str) -> dict:
    """execute_one_node's node preparation: resolve input contracts, mark terminal."""
    resolved = [{**spec, "result": outputs[spec["from_id"]]} for spec in node.get("inputs", [])]
    return {
        **node,
        "inputs": resolved,
        "is_terminal": node["id"] == terminal_id,
        "answer_format_hint": FORMAT_HINTS[scorer] if node["id"] == terminal_id and scorer in FORMAT_HINTS else None,
    }


def execute_plan_real(plan: dict, backend: RealChat, assign: dict[str, str], scorer: str,
                      fixed: dict[str, dict] | None = None) -> dict[str, dict]:
    """Run every subtask in topological order on its assigned tier -> {sid: call dict}.

    fixed: per-sid call dicts to reuse instead of calling (the reference results of
    nodes that don't depend on a swapped node, same as the legacy backend). Values
    must carry "result_value" for downstream input resolution.
    """
    by_id = {s["id"]: s for s in plan["subtasks"]}
    nodes_by_id = by_id
    results: dict[str, dict] = dict(fixed or {})
    outputs = {sid: r["result_value"] for sid, r in results.items()}
    for sid in nx.topological_sort(plan_graph(plan)):
        if sid in results:
            continue
        node = by_id[sid]
        deps = node["depends_on"]
        failed_parents = [p for p in deps if outputs.get(p) is None]
        if failed_parents:
            results[sid] = skipped_call(sid, f"parent(s) failed: {failed_parents}")
            outputs[sid] = None
            continue
        node_exec = _node_for_execution(node, outputs, plan["terminal_id"], scorer)
        parent_outputs = {p: outputs[p] for p in deps}
        messages = make_node_messages(
            node_exec, parent_outputs,
            original_query=plan["query"],
            parent_nodes={p: nodes_by_id[p] for p in deps},
        )
        call = backend(assign[sid], messages, node["output_type"])
        results[sid] = call
        outputs[sid] = call["result_value"] if call["status"] == "succeeded" else None
    return results


def direct_plan(query: str, scorer: str) -> dict:
    """The whole question as a single-node plan through the same real path."""
    return {
        "query": query,
        "terminal_id": "s1",
        "subtasks": [{
            "id": "s1",
            "description": query,
            "task_type": "other",
            "output_name": "final_answer",
            "output_type": DIRECT_OUTPUT_TYPE.get(scorer, "text"),
            "depends_on": [],
            "inputs": [],
            "is_terminal": True,
            "impact_level": "very_high",
        }],
    }


# ---------------------------------------------------------------- latency accounting


def run_timing(plan: dict, calls: dict[str, dict]) -> dict:
    """Sum of call latencies and the longest dependency path of latencies."""
    order = list(nx.topological_sort(plan_graph(plan)))
    by_id = {s["id"]: s for s in plan["subtasks"]}
    crit = {}
    for sid in order:
        deps = by_id[sid]["depends_on"]
        crit[sid] = calls[sid]["latency_s"] + (max(crit[p] for p in deps) if deps else 0.0)
    return {"latency_sum_s": round(sum(c["latency_s"] for c in calls.values()), 3),
            "critical_path_s": round(max(crit.values(), default=0.0), 3)}
