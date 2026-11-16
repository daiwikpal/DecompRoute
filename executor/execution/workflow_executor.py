"""Orchestrate the workflow"""

from __future__ import annotations

from graphlib import TopologicalSorter
from pathlib import Path
from uuid import uuid4
import time
import re

from .escalation import execute_with_escalation
from .accounting import summarize_executions
from .persistence import save_execution_log


def execute_workflow(
    decomposition,
    initial_tiers,
    *,
    output_dir="execution_outputs/workflows",
    stop_on_review=False,
    supervisor=None,
    escalation_policy=None,
):
    #normalize tire values.
    initial_tiers = {
        node_id: tier.strip().casefold()
        for node_id, tier in initial_tiers.items()
    }
    
    nodes = decomposition["subtasks"]
    nodes_by_id = {node["id"]: node for node in nodes}
    terminal_id = decomposition["terminal_id"]

    if len(nodes_by_id) != len(nodes):
        raise ValueError("Duplicate subtask IDs.")

    if terminal_id not in nodes_by_id:
        raise ValueError(f"Unknown terminal_id: {terminal_id!r}")

    missing_routes = set(nodes_by_id) - set(initial_tiers)
    if missing_routes:
        raise ValueError(
            f"Missing hardcoded routes: {sorted(missing_routes)}"
        )

    graph = {}

    for node in nodes:
        node_id = node["id"]
        dependencies = node["depends_on"]

        if (
            not isinstance(dependencies, list)
            or any(not isinstance(dep, str) for dep in dependencies)
            or len(dependencies) != len(set(dependencies))
        ):
            raise ValueError(
                f"{node_id}: depends_on must contain unique string IDs."
            )

        unknown = set(dependencies) - set(nodes_by_id)
        if unknown:
            raise ValueError(
                f"{node_id}: unknown dependencies: {sorted(unknown)}"
            )

        if initial_tiers[node_id] not in (
            "small", "medium", "large", "ensemble"
        ):
            raise ValueError(
                f"{node_id}: invalid initial tier "
                f"{initial_tiers[node_id]!r}"
            )

        if node.get("impact_level") not in (
            "low", "high", "very_high"
        ):
            raise ValueError(
                f"{node_id}: missing or invalid impact_level."
            )

        graph[node_id] = dependencies

    # Validate dependency ordering/cycles before making model calls.
    execution_order = list(TopologicalSorter(graph).static_order())

    prompt_slug = re.sub(
        r"[^a-z0-9]+",
        "-",
        decomposition["query"].lower(),
    ).strip("-")

    #File name when saving output.
    prompt_slug = prompt_slug[:70].rstrip("-") or "workflow"
    run_id = f"{prompt_slug}-{uuid4().hex[:8]}"

    run_dir = (
        Path(output_dir) / run_id
        if output_dir is not None
        else None
    )

    subtask_dir = (
        run_dir / "subtasks"
        if run_dir is not None
        else None
    )

    started = time.perf_counter()
    outputs = {}
    node_results = {}
    executions = []
    needs_review = False
    stopped_at = None
    error = None
    status = "succeeded"

    for node_id in execution_order:
        node = nodes_by_id[node_id]

        try:
             # Pass typed values from direct parents only.
            parent_outputs = {
                parent_id: outputs[parent_id]
                for parent_id in node["depends_on"]
            }
        
            resolved_input_records = [
            {
                **input_spec,
                "result": outputs[input_spec["from_id"]],
            }
            for input_spec in node.get("inputs", [])
            ]
            
            node_for_execution = {**node, "inputs": resolved_input_records,}
            
            result = execute_with_escalation(
                node=node_for_execution,
                parent_outputs=parent_outputs,
                model_tier=initial_tiers[node_id],
                request_id=f"{run_id}-{node_id}",
                supervisor=supervisor,
                escalation_policy=escalation_policy,
                output_dir=subtask_dir,
            )
        except Exception as exc:
            status = "failed"
            stopped_at = node_id
            error = f"{type(exc).__name__}: {exc}"
            needs_review = True
            break

        node_results[node_id] = result
        executions.extend(result["executions"])

        node_needs_review = result["escalation"]["needs_review"]
        needs_review = needs_review or node_needs_review

        print(
            node_id,
            f"initial={initial_tiers[node_id]}",
            f"final={result['final_attempt_tier']}",
            f"status={result['status']}",
            f"result={result['result']!r}",
            f"needs_review={node_needs_review}",
        )

        if result["status"] != "succeeded":
            status = "failed"
            stopped_at = node_id
            error = f"Subtask {node_id} failed; see node_results."
            needs_review = True
            break

        outputs[node_id] = result["result"]

        if stop_on_review and node_needs_review:
            status = "needs_review"
            stopped_at = node_id
            break

    workflow_result = {
        "run_id": run_id,
        "query": decomposition["query"],
        "status": status,
        "terminal_id": terminal_id,
        "final_answer": (
            outputs.get(terminal_id)
            if status == "succeeded"
            else None
        ),
        "needs_review": needs_review,
        "stopped_at": stopped_at,
        "error": error,
        "execution_order": execution_order,
        "initial_tiers": dict(initial_tiers),
        "outputs": outputs,
        "node_results": node_results,
        "executions": executions,
        "accounting": summarize_executions(executions),
    }

    workflow_result["accounting"]["workflow_wall_clock_s"] = (
        time.perf_counter() - started
    )

    if run_dir is not None:
        final_payload = {
            "run_id": run_id,
            "query": decomposition["query"],
            "status": workflow_result["status"],
            "terminal_id": terminal_id,
            "final_answer": workflow_result["final_answer"],
            "needs_review": workflow_result["needs_review"],
            "stopped_at": workflow_result["stopped_at"],
            "error": workflow_result["error"],
            "subtask_outputs": workflow_result["outputs"],
        }

        save_execution_log(
            final_payload,
            run_dir,
            f"{run_id}-final-answer",
            filename="final_answer.json",
        )

        workflow_result["final_answer_file"] = final_payload.get("saved_to")
        workflow_result["final_answer_save_error"] = final_payload.get(
            "save_error"
        )

        save_execution_log(
            workflow_result,
            run_dir,
            f"{run_id}-summary",
            filename="workflow_summary.json",
        )

    return workflow_result