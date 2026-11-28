"""Validation, repair and dependency-impact scoring for planner output."""
from __future__ import annotations

import re
from dataclasses import dataclass

import networkx as nx

from .schema import (
    ImpactLevel,
    InputSpec,
    OutputType,
    Plan,
    PlanDraft,
    Subtask,
    SubtaskDraft,
    TaskType,
)


class PlanError(ValueError):
    """The draft cannot be turned into a valid DAG."""


# Reading-comprehension queries (e.g. HotpotQA) carry their source text after this
# header; the number check looks only at the question before it.
CONTEXT_MARKER = "Context paragraphs:"
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_FIRST_OPTION = re.compile(r"\n\s*A[.)] ")  # start of a multiple-choice option list


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)}


def _question_text(query: str) -> str:
    """The question itself, without context paragraphs or multiple-choice options."""
    question = query.split(CONTEXT_MARKER, 1)[0]
    return _FIRST_OPTION.split(question, 1)[0]


@dataclass(frozen=True)
class ImpactConfig:
    reach_weight: float = 0.7
    bottleneck_weight: float = 0.3
    high_threshold: float = 0.45
    very_high_threshold: float = 0.8


def _graph(subtasks: list[SubtaskDraft]) -> nx.DiGraph:
    G = nx.DiGraph()
    G.add_nodes_from(s.id for s in subtasks)
    for s in subtasks:
        G.add_edges_from((parent, s.id) for parent in s.depends_on)
    return G


def repair_draft(query: str, draft: PlanDraft, max_subtasks: int) -> tuple[PlanDraft, list[str]]:
    """Fix recoverable problems and raise PlanError on the rest.

    Returns the repaired draft and a list of human-readable repairs so they can
    be logged and counted during evaluation.
    """
    subtasks = [s.model_copy(deep=True) for s in draft.subtasks]
    issues: list[str] = []

    if not subtasks:
        raise PlanError("plan has no subtasks")

    ids = [s.id for s in subtasks]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise PlanError(f"duplicate subtask ids: {dupes}")

    known = set(ids)
    for s in subtasks:
        kept: list[str] = []
        for parent in s.depends_on:
            if parent == s.id:
                issues.append(f"{s.id}: dropped self-dependency")
            elif parent not in known:
                issues.append(f"{s.id}: dropped unknown dependency {parent!r}")
            elif parent not in kept:
                kept.append(parent)
        s.depends_on = kept

    seen: set[str] = set()
    for s in subtasks:
        if s.output_name in seen:
            renamed = f"{s.output_name}_{s.id}"
            issues.append(f"{s.id}: renamed duplicate output {s.output_name!r} to {renamed!r}")
            s.output_name = renamed
        seen.add(s.output_name)

    G = _graph(subtasks)
    if not nx.is_directed_acyclic_graph(G):
        raise PlanError(f"dependency cycle: {nx.find_cycle(G)}")

    # Subtasks never see the original question, so every number in it must be
    # copied into some description. Dropped numbers are the main way plans for
    # math word problems go wrong; a single node runs the query as-is instead.
    if len(subtasks) > 1:
        missing = _numbers(_question_text(query)) - _numbers(" ".join(s.description for s in subtasks))
        if missing:
            raise PlanError(f"numbers from the question missing from every subtask: {sorted(missing)}")

    # The plan must end in exactly one terminal node. In a finite DAG every node
    # reaches some sink, so a single sink means every subtask feeds the answer.
    sinks = [s.id for s in subtasks if G.out_degree(s.id) == 0]
    if len(sinks) > 1:
        final_id = "s_final"
        while final_id in known:
            final_id += "_"
        subtasks.append(
            SubtaskDraft(
                id=final_id,
                description=f"Using the results provided, answer this question: {query}",
                task_type=TaskType.SYNTHESIS,
                output_name="final_answer",
                output_type=OutputType.TEXT,
                depends_on=sinks,
                complexity=2,
            )
        )
        issues.append(f"added synthesis node {final_id} joining sinks {sinks}")

    # Checked last so the added synthesis node counts towards the limit.
    if len(subtasks) > max_subtasks:
        raise PlanError(f"plan has {len(subtasks)} subtasks, limit is {max_subtasks}")

    return PlanDraft(subtasks=subtasks), issues


def _bottlenecks(G: nx.DiGraph, terminal: str) -> set[str]:
    """Nodes that every source-to-terminal path passes through.

    This is the directed counterpart of an articulation point: if one of these
    nodes is wrong, no route to the final answer avoids it. Computed as the
    dominators of the terminal after joining all sources under a virtual root.
    """
    root = ("__root__",)
    H = G.copy()
    H.add_edges_from((root, n) for n in G if G.in_degree(n) == 0)
    idom = nx.immediate_dominators(H, root)
    found, node = set(), terminal
    while node != root:
        found.add(node)
        node = idom[node]
    return found


def compute_impact(G: nx.DiGraph, terminal: str, cfg: ImpactConfig = ImpactConfig()) -> dict[str, dict]:
    n = G.number_of_nodes()
    bottlenecks = _bottlenecks(G, terminal)
    impact = {}
    for node in G:
        reach = (len(nx.descendants(G, node)) + 1) / n
        is_bottleneck = node in bottlenecks
        score = cfg.reach_weight * reach + cfg.bottleneck_weight * is_bottleneck
        if score >= cfg.very_high_threshold:
            level = ImpactLevel.VERY_HIGH
        elif score >= cfg.high_threshold:
            level = ImpactLevel.HIGH
        else:
            level = ImpactLevel.LOW
        impact[node] = {
            "reach": round(reach, 4),
            "is_bottleneck": is_bottleneck,
            "dependency_impact": round(score, 4),
            "impact_level": level,
        }
    return impact


def build_plan(
    query: str,
    draft: PlanDraft,
    impact_cfg: ImpactConfig = ImpactConfig(),
    is_fallback: bool = False,
) -> Plan:
    """Turn an already-repaired draft into a Plan with contracts and impact scores."""
    G = _graph(draft.subtasks)
    sinks = [n for n in G if G.out_degree(n) == 0]
    if len(sinks) != 1:
        raise PlanError(f"expected one terminal node, found {sinks}; run repair_draft first")
    terminal = sinks[0]

    impact = compute_impact(G, terminal, impact_cfg)
    by_id = {s.id: s for s in draft.subtasks}
    subtasks = []
    for s in draft.subtasks:
        inputs = [
            InputSpec(from_id=p, name=by_id[p].output_name, type=by_id[p].output_type)
            for p in s.depends_on
        ]
        subtasks.append(
            Subtask(**s.model_dump(), inputs=inputs, is_terminal=s.id == terminal, **impact[s.id])
        )

    # An undivided query is the query-level case: run the original text as-is
    # instead of a planner paraphrase that may drop details (e.g. code stubs).
    if len(subtasks) == 1:
        subtasks[0].description = query

    return Plan(query=query, subtasks=subtasks, terminal_id=terminal, is_fallback=is_fallback)


def single_node_plan(query: str, impact_cfg: ImpactConfig = ImpactConfig()) -> Plan:
    """Fallback used when the planner output cannot be repaired."""
    draft = PlanDraft(
        subtasks=[
            SubtaskDraft(
                id="s1",
                description=query,
                task_type=TaskType.REASONING,
                output_name="final_answer",
                output_type=OutputType.TEXT,
                complexity=3,
            )
        ]
    )
    return build_plan(query, draft, impact_cfg, is_fallback=True)
