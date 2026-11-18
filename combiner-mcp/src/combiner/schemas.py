"""Data contracts for inputs and outputs of the Combiner."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class SubtaskOutput(BaseModel):
    """Normalized representation of one Decomposer/Executor subtask result.

    ``not_executed`` is an accounting state, not a fabricated Executor result:
    it records a planned task for which no result was returned.
    """

    model_config = ConfigDict(extra="allow")

    task_id: str
    task_type: str = "other"
    description: str = ""
    output_name: str | None = None
    output_type: str | None = None
    status: Literal["success", "partial", "failed", "not_executed"] = "success"
    output: Any
    depends_on: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    is_terminal: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CombinedOutput(BaseModel):
    """Synthesized answer and traceability/completeness metadata."""

    answer: str
    
    # Typed child-node output for Executor integration.
    # Legacy answer-only synthesis leaves these fields unset.
    result_value: Any = None
    result_type: Literal[
        "number", "text", "list", "boolean", "code", "label"
    ] | None = None
    source_task_ids: list[str]
    combination_confidence: float = Field(ge=0.0, le=1.0)
    confidence_reason: str
    executions: list[dict[str, Any]] = Field(default_factory=list)
    workflow_metadata: dict[str, Any] = Field(default_factory=dict)
    unexecuted_task_ids: list[str] = Field(default_factory=list)
    failed_task_ids: list[str] = Field(default_factory=list)
    partial_task_ids: list[str] = Field(default_factory=list)
    unidentified_unexecuted_count: int = Field(default=0, ge=0)
    # Retained for compatibility with earlier demo output contracts. The main
    # combination path is synthesis-only and does not populate this field.
    verification_results: list[dict[str, Any]] = Field(default_factory=list)
    unresolved_issues: list[str] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
