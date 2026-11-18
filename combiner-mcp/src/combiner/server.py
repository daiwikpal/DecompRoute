"""MCP entry point for the DecompRoute Combiner."""

from typing import Any

from mcp.server import MCPServer

from combiner.schemas import SubtaskOutput
from combiner.errors import IncompleteWorkflowError, NoUsableSubtaskOutputsError
from combiner.processor import combine_outputs
from combiner.integrations.executor_adapter import adapt_executor_workflow
from combiner.tools.classification_tools import validate_classification_output
from combiner.tools.math_tools import verify_math_output
from combiner.tools.qa_tools import assess_qa_evidence
from combiner.tools.code_tools import run_code_tests as execute_code_tests
from combiner.synthesis import CombinerSynthesisError

mcp = MCPServer("DecompRoute Combiner")


def _combine_normalized_payload(
    user_question: str,
    subtask_outputs: list[dict[str, Any]],
    workflow_metadata: dict[str, Any] | None = None,
    *,
    output_type: str | None = None,
    result_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    outputs = [
        SubtaskOutput.model_validate(item)
        for item in subtask_outputs
    ]

    try:
        result = combine_outputs(
            question=user_question,
            outputs=outputs,
            workflow_metadata=workflow_metadata,
            output_type=output_type,
            result_schema=result_schema,
        )

    except NoUsableSubtaskOutputsError as exc:
        return {
            "status": "rejected",
            "error_code": "no_usable_subtask_outputs",
            "error": str(exc),
            "unexecuted_task_ids": exc.unexecuted_task_ids,
            "executions": [],
        }

    except CombinerSynthesisError as exc:
        return {
            "status": "failed",
            "error_code": "synthesis_failed",
            "error": str(exc),
            "executions": exc.executions,
        }

    payload = result.model_dump(mode="json")

    # Structural validation errors must not appear as success.
    if result.validation_errors:
        payload.update({
            "status": "failed",
            "error_code": "output_validation_failed",
            "error": "; ".join(result.validation_errors),
        })
    else:
        payload["status"] = "succeeded"

    return payload


@mcp.tool()
def combine_subtask_outputs(
    user_question: str,
    subtask_outputs: list[dict[str, Any]],
    workflow_metadata: dict[str, Any] | None = None,
    output_type: str | None = None,
    result_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Synthesize supplied results, optionally as a typed child-node value.

    When output_type is supplied, user_question must contain the
    child node's instruction. The original workflow query may be
    supplied separately in workflow_metadata as context.
    """
    return _combine_normalized_payload(
        user_question=user_question,
        subtask_outputs=subtask_outputs,
        workflow_metadata=workflow_metadata,
        output_type=output_type,
        result_schema=result_schema,
    )

@mcp.tool()
def combine_executor_workflow(
    decomposition: dict[str, Any],
    workflow_result: dict[str, Any],
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Adapt and combine the native output returned by Executor.execute_workflow."""
    try:
        payload = adapt_executor_workflow(
            decomposition,
            workflow_result,
            allow_partial=allow_partial,
        )
    except IncompleteWorkflowError as exc:
        return {
            "status": "rejected",
            "error_code": "incomplete_workflow",
            "error": str(exc),
            "workflow_status": exc.workflow_status,
            "allow_partial_required": True,
            "incomplete_task_ids": exc.incomplete_task_ids,
        }

    return _combine_normalized_payload(
        user_question=payload["user_question"],
        subtask_outputs=payload["subtask_outputs"],
        workflow_metadata=payload["workflow_metadata"],
    )


# These specialized tools remain independently callable. The main synthesis
# pipeline intentionally does not invoke them; it combines existing outputs.
@mcp.tool()
def validate_classification(
    output: dict[str, Any],
    allowed_labels: list[str],
) -> dict[str, Any]:
    """Independently validate a classification label and confidence range."""
    return validate_classification_output(output=output, allowed_labels=allowed_labels)


@mcp.tool()
def verify_math(
    expression: str,
    claimed_result: int | float,
) -> dict[str, Any]:
    """Independently check a claimed result against an arithmetic expression."""
    return verify_math_output(expression=expression, claimed_result=claimed_result)


@mcp.tool()
def assess_qa(
    question: str,
    proposed_answer: str,
    evidence: list[str],
) -> dict[str, Any]:
    """Independently assess whether supplied evidence supports a QA answer."""
    return assess_qa_evidence(
        question=question,
        proposed_answer=proposed_answer,
        evidence=evidence,
    )


@mcp.tool()
def run_code_tests(
    source_code: str,
    test_code: str,
    timeout_seconds: int = 10,
) -> dict[str, Any]:
    """Independently run Python unit tests in a restricted Docker container."""
    return execute_code_tests(
        source_code=source_code,
        test_code=test_code,
        timeout_seconds=timeout_seconds,
    )


if __name__ == "__main__":
    mcp.run()
