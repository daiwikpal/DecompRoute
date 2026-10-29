"""Data model for decomposed queries.

The planner LLM emits a PlanDraft: subtask ids, descriptions, output contracts,
dependencies and a complexity estimate. After validation, dag.build_plan turns it
into a Plan whose Subtasks also carry their input contract and dependency-impact
features. Those are computed from the graph, not predicted by the LLM.
"""
from __future__ import annotations

import re
from enum import Enum

import networkx as nx
from pydantic import BaseModel, Field, field_validator


class TaskType(str, Enum):
    LOOKUP = "lookup"                  # recall a fact
    EXTRACTION = "extraction"          # pull values out of given text
    ARITHMETIC = "arithmetic"
    REASONING = "reasoning"
    CODE = "code"
    CLASSIFICATION = "classification"
    SYNTHESIS = "synthesis"            # combine parent outputs into an answer


class OutputType(str, Enum):
    NUMBER = "number"
    TEXT = "text"
    LIST = "list"
    BOOLEAN = "boolean"
    CODE = "code"
    LABEL = "label"


class ImpactLevel(str, Enum):
    LOW = "low"
    HIGH = "high"
    VERY_HIGH = "very_high"


def _coerce_enum(value, enum_cls: type[Enum], default: Enum):
    # Small planners drift off the allowed vocabulary ("math", "string", ...).
    # Map unknown values to a default instead of rejecting the whole plan.
    if isinstance(value, enum_cls):
        return value
    text = str(value).strip().lower()
    return enum_cls(text) if text in {e.value for e in enum_cls} else default


class SubtaskDraft(BaseModel):
    """One subtask as emitted by the planner."""

    id: str = Field(description='Unique id such as "s1".')
    description: str = Field(
        description="Self-contained instruction. The executor sees only this text "
        "and the outputs of the subtasks listed in depends_on."
    )
    task_type: TaskType
    output_name: str = Field(description="snake_case name other subtasks use to refer to this output.")
    output_type: OutputType
    depends_on: list[str] = Field(default_factory=list, description="Ids of subtasks whose outputs this one needs.")
    complexity: int = Field(description="1 (trivial) to 5 (hard).")

    @field_validator("id", mode="before")
    @classmethod
    def _id_to_str(cls, v):
        return str(v).strip()

    @field_validator("depends_on", mode="before")
    @classmethod
    def _deps_to_list(cls, v):
        if v is None:
            return []
        if isinstance(v, (str, int)):
            v = str(v).split(",")
        return [str(d).strip() for d in v if str(d).strip()]

    @field_validator("output_name", mode="before")
    @classmethod
    def _snake_case(cls, v):
        name = re.sub(r"\W+", "_", str(v).strip().lower()).strip("_")
        return name or "output"

    @field_validator("task_type", mode="before")
    @classmethod
    def _task_type(cls, v):
        return _coerce_enum(v, TaskType, TaskType.REASONING)

    @field_validator("output_type", mode="before")
    @classmethod
    def _output_type(cls, v):
        return _coerce_enum(v, OutputType, OutputType.TEXT)

    @field_validator("complexity", mode="before")
    @classmethod
    def _clamp_complexity(cls, v):
        try:
            v = int(v)
        except (TypeError, ValueError):
            return 3
        return min(max(v, 1), 5)


class PlanDraft(BaseModel):
    """Raw planner output. This is also the JSON schema used for constrained decoding."""

    subtasks: list[SubtaskDraft]


class InputSpec(BaseModel):
    """One entry of a subtask's input contract: a parent's output."""

    from_id: str
    name: str
    type: OutputType


class Subtask(SubtaskDraft):
    inputs: list[InputSpec] = Field(default_factory=list)
    is_terminal: bool = False
    # Fraction of the plan's nodes whose result depends on this node, itself included.
    reach: float = 0.0
    # Every path from a source to the terminal passes through this node.
    is_bottleneck: bool = False
    dependency_impact: float = 0.0
    impact_level: ImpactLevel = ImpactLevel.LOW


class Plan(BaseModel):
    query: str
    subtasks: list[Subtask]
    terminal_id: str
    is_fallback: bool = False

    def __len__(self) -> int:
        return len(self.subtasks)

    def get(self, subtask_id: str) -> Subtask:
        for s in self.subtasks:
            if s.id == subtask_id:
                return s
        raise KeyError(subtask_id)

    def to_networkx(self) -> nx.DiGraph:
        """Edges point from parent to child (data flow direction)."""
        G = nx.DiGraph()
        for s in self.subtasks:
            G.add_node(s.id, subtask=s)
        for s in self.subtasks:
            for parent in s.depends_on:
                G.add_edge(parent, s.id)
        return G

    def topological_order(self) -> list[str]:
        return list(nx.topological_sort(self.to_networkx()))

    def summary(self) -> str:
        lines = []
        for sid in self.topological_order():
            s = self.get(sid)
            deps = ",".join(s.depends_on) or "-"
            mark = " *terminal*" if s.is_terminal else ""
            lines.append(
                f"{s.id:<8} <- {deps:<10} [{s.task_type.value}, c={s.complexity}, "
                f"impact={s.dependency_impact:.2f} {s.impact_level.value}]{mark}\n"
                f"         {s.description}\n"
                f"         -> {s.output_name}: {s.output_type.value}"
            )
        return "\n".join(lines)
