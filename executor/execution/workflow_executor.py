"""Orchestrate the workflow"""

from __future__ import annotations

from graphlib import TopologicalSorter
from pathlib import Path
from uuid import uuid4
import time
import re
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy

from .escalation import execute_with_escalation, execute_combiner_node
from .accounting import summarize_executions
from .persistence import save_execution_log
from .prompts import FORMAT_HINTS


def execute_workflow(
    decomposition,
    initial_tiers,
    *,
    output_dir="execution_outputs/workflows",
    stop_on_review=False,
    supervisor=None,
    escalation_policy=None,
    enable_combiner: bool = False,
    max_concurrent_nodes: int = 1,
    include_query_context: bool = False,
    answer_format: str | None = None,
):
    
    if not isinstance(enable_combiner, bool):
        raise TypeError("enable_combiner must be a bool.")
    if include_query_context is True:
        query_context_mode = "all"
    elif include_query_context is False:
        query_context_mode = "none"
    elif include_query_context in ("none", "terminal", "all"):
        query_context_mode = include_query_context
    else:
        raise ValueError(
            "include_query_context must be a bool or one of "
            "'none', 'terminal', 'all'."
        )

    if answer_format is not None and answer_format not in FORMAT_HINTS:
        raise ValueError(
            f"answer_format must be one of {sorted(FORMAT_HINTS)}"
        )
    
    if (
        type(max_concurrent_nodes) is not int
        or max_concurrent_nodes < 1
    ):
        raise ValueError(
            "max_concurrent_nodes must be a positive integer."
        )

    # Default execution constructs node-local supervisor/policy objects.
    # Do not concurrently share custom objects until their thread safety
    # has been established.
    if max_concurrent_nodes > 1 and (
        supervisor is not None or escalation_policy is not None
    ):
        raise ValueError(
            "Concurrent execution currently requires supervisor=None "
            "and escalation_policy=None. Custom shared objects have "
            "not yet been verified as thread-safe."
        )
        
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
    router_feedback = {}
    needs_review = False
    stopped_at = None
    error = None
    status = "succeeded"

    ### Modified code for multi-threading
    submitted_order = []
    completion_order = []
    exception_node_ids = []

    def execute_one_node(
        node,
        parent_outputs_snapshot,
        parent_results_snapshot,
    ):
        resolved_input_records = [
            {
                **input_spec,
                "result": parent_outputs_snapshot[
                    input_spec["from_id"]
                ],
            }
            for input_spec in node.get("inputs", [])
        ]

        node_for_execution = {
            **node,
            "inputs": resolved_input_records,
            "is_terminal": node["id"] == terminal_id,
            "answer_format_hint": (
                FORMAT_HINTS[answer_format]
                if answer_format and node["id"] == terminal_id
                else None
            ),
        }

        task_type = getattr(
            node.get("task_type"),
            "value",
            node.get("task_type"),
        )

        common_kwargs = {
            "node": node_for_execution,
            "parent_outputs": parent_outputs_snapshot,
            "model_tier": initial_tiers[node["id"]],
            "request_id": f"{run_id}-{node['id']}",
            "supervisor": supervisor,
            "escalation_policy": escalation_policy,
            "output_dir": subtask_dir,
        }

        prompt_context = {}
        wants_context = (
            query_context_mode == "all"
            or (query_context_mode == "terminal" and node["id"] == terminal_id)
        )
        if wants_context:
            prompt_context = {
                "original_query": decomposition["query"],
                "parent_nodes": {
                    parent_id: nodes_by_id[parent_id]
                    for parent_id in node["depends_on"]
                },
            }

        use_combiner = (
            enable_combiner
            and task_type == "synthesis"
            and len(node["depends_on"]) > 1
        )

        if use_combiner:
            return execute_combiner_node(
                **common_kwargs,
                parent_results=parent_results_snapshot,
                original_query=decomposition["query"],
            )

        result = execute_with_escalation(**common_kwargs, **prompt_context)
        result.setdefault(
            "execution_route",
            "ordinary_executor",
        )
        return result

    def print_node_result(node_id, result):
        escalation = result["escalation"]
        supervision = result.get("supervision") or {}
        cross_check = result.get("cross_check") or {}
        accounting = result["accounting"]

        review_status = supervision.get("review_status")
        supervision_label = (
            review_status
            if review_status in {
                "error", "skipped", "not_configured"
            }
            else supervision.get("verdict") or "unknown"
        )

        reviewer_calls = sum(
            record.get("tier") == "reviewer"
            for record in result["executions"]
        )
        retry_count = sum(
            retry["count"]
            for retry in escalation.get(
                "same_tier_retries", []
            )
        )
        elapsed_s = accounting.get("executor_wall_clock_s")

        print(
            node_id,
            f"route={result.get('execution_route', 'ordinary_executor')}",
            f"initial={initial_tiers[node_id]}",
            f"final={result['final_attempt_tier']}",
            f"status={result['status']}",
            f"accepted={result.get('accepted')}",
            f"result={result['result']!r}",
            f"needs_review={escalation['needs_review']}",
        )
        print(
            "  ",
            f"supervision={supervision_label}",
            f"reviewer_calls={reviewer_calls}",
            f"escalations={escalation.get('escalation_count', 0)}",
            f"retries={retry_count}",
            f"cross_check={cross_check.get('resolution', 'not_requested')}",
        )
        print(
            "  ",
            f"model_calls={accounting['model_call_count']}",
            f"elapsed={elapsed_s:.2f}s"
            if elapsed_s is not None
            else "elapsed=unknown",
        )

    sorter = TopologicalSorter(graph)
    sorter.prepare()

    ready = deque(sorter.get_ready())
    running = {}
    stop_submitting = False
    order_index = {
        node_id: index
        for index, node_id in enumerate(execution_order)
    }

    with ThreadPoolExecutor(
        max_workers=max_concurrent_nodes,
        thread_name_prefix="decomproute",
    ) as pool:
        while ready or running:
            while (
                ready
                and not stop_submitting
                and len(running) < max_concurrent_nodes
            ):
                node_id = ready.popleft()
                node = nodes_by_id[node_id]

                parent_outputs_snapshot = deepcopy({
                    parent_id: outputs[parent_id]
                    for parent_id in node["depends_on"]
                })
                parent_results_snapshot = deepcopy({
                    parent_id: node_results[parent_id]
                    for parent_id in node["depends_on"]
                })

                future = pool.submit(
                    execute_one_node,
                    deepcopy(node),
                    parent_outputs_snapshot,
                    parent_results_snapshot,
                )
                running[future] = node_id
                submitted_order.append(node_id)

            if not running:
                break

            finished, _ = wait(
                tuple(running),
                return_when=FIRST_COMPLETED,
            )

            # Stable processing order when several futures are ready.
            finished = sorted(
                finished,
                key=lambda future: order_index[running[future]],
            )

            for future in finished:
                node_id = running.pop(future)
                completion_order.append(node_id)

                try:
                    result = future.result()
                except Exception as exc:
                    exception_node_ids.append(node_id)
                    needs_review = True
                    stop_submitting = True

                    if status != "failed":
                        stopped_at = node_id
                        error = f"{type(exc).__name__}: {exc}"

                    status = "failed"
                    continue

                node_results[node_id] = result
                executions.extend(result["executions"])

                feedback = result.get("router_feedback")
                if (
                    isinstance(feedback, dict)
                    and type(feedback.get("is_correct")) is bool
                ):
                    router_feedback[node_id] = {
                        "confidence": feedback.get("confidence"),
                        "is_correct": feedback["is_correct"],
                    }

                node_needs_review = bool(
                    result["escalation"]["needs_review"]
                )
                needs_review = needs_review or node_needs_review

                print_node_result(node_id, result)

                if result["status"] != "succeeded":
                    needs_review = True
                    stop_submitting = True

                    if status != "failed":
                        stopped_at = node_id
                        error = (
                            f"Subtask {node_id} failed; "
                            "see node_results."
                        )

                    status = "failed"
                    continue

                outputs[node_id] = result["result"]

                if stop_on_review and node_needs_review:
                    stop_submitting = True

                    if status == "succeeded":
                        status = "needs_review"
                        stopped_at = node_id

                if not stop_submitting:
                    sorter.done(node_id)

            # Process the full completed batch before submitting more.
            if not stop_submitting:
                ready.extend(sorter.get_ready())
            else:
                ready.clear()

            # Already-running work is drained by subsequent iterations.
            # Its results and executions are still collected.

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
        "max_concurrent_nodes": max_concurrent_nodes,
        "submitted_order": submitted_order,
        "completion_order": completion_order,
        "unexecuted_node_ids": [
            node_id
            for node_id in execution_order
            if node_id not in submitted_order
        ],
        "exception_node_ids": exception_node_ids,
        "initial_tiers": dict(initial_tiers),
        "combiner_enabled": enable_combiner,
        "include_query_context": query_context_mode,
        "answer_format": answer_format,
        "outputs": outputs,
        "node_results": node_results,
        "router_feedback": router_feedback,
        "executions": executions,
        "accounting": summarize_executions(executions),
    }

    accounting_incomplete_node_ids = list(dict.fromkeys([
        *exception_node_ids,
        *[
            node_id
            for node_id, result in node_results.items()
            if result.get("accounting_incomplete", False)
        ],
    ]))

    workflow_accounting = workflow_result["accounting"]
    workflow_accounting["known_model_call_count"] = len(executions)
    workflow_accounting["complete"] = (
        not accounting_incomplete_node_ids
    )
    workflow_accounting["incomplete_node_ids"] = (
        accounting_incomplete_node_ids
    )

    if accounting_incomplete_node_ids:
        workflow_accounting["model_call_count"] = None

        for field in (
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "latency_s",
            "server_total_s",
        ):
            workflow_accounting[field]["total"] = None
            workflow_accounting[field]["complete"] = False

    # Adding the aggregate summary shown as output in workflow_result file
    workflow_result["accounting"]["workflow_wall_clock_s"] = (
        time.perf_counter() - started
    )
    
    execution_summary = {
        "completed_subtask_count": sum(
            result["status"] == "succeeded"
            for result in node_results.values()
        ),
        "total_subtask_count": len(nodes),
        "model_call_count": workflow_result["accounting"]["model_call_count"],
        "reviewer_model_call_count": sum(
            record.get("tier") == "reviewer"
            for record in executions
        ),
        "reviewer_model_success_count": sum(
            record.get("tier") == "reviewer"
            and record.get("status") == "succeeded"
            for record in executions
        ),
        "escalation_count": sum(
            result["escalation"].get("escalation_count", 0)
            for result in node_results.values()
        ),
        "same_tier_retry_count": sum(
            retry["count"]
            for result in node_results.values()
            for retry in result["escalation"].get("same_tier_retries", [])
        ),
        "cross_check_count": sum(
            bool(result.get("cross_check", {}).get("performed"))
            for result in node_results.values()
        ),
        "cross_check_follow_up_count": sum(
            bool(result.get("cross_check", {}).get("follow_up_performed"))
            for result in node_results.values()
        ),
        "known_model_call_count": (
            workflow_result["accounting"]["known_model_call_count"]
        ),
        "accounting_complete": (
            workflow_result["accounting"]["complete"]
        ),
        "combiner_node_count": sum(
            result.get("execution_route") == "combiner"
            for result in node_results.values()
        ),
        "combiner_model_call_count": sum(
            record.get("tier") == "combiner"
            for record in executions
        ),
        "router_feedback_count": len(router_feedback),
        "workflow_wall_clock_s": (
            workflow_result["accounting"]["workflow_wall_clock_s"]
        ),
    }
    workflow_result["execution_summary"] = execution_summary

    total_tokens = workflow_result["accounting"]["total_tokens"]["total"]

    print("\nWorkflow summary:")
    print(
        f"  status={workflow_result['status']}",
        f"needs_review={workflow_result['needs_review']}",
        f"subtasks_succeeded="
        f"{execution_summary['completed_subtask_count']}/{len(nodes)}",
    )
    print(
        f"  model_calls={execution_summary['model_call_count']}",
        f"known_calls={execution_summary['known_model_call_count']}",
        f"accounting_complete={execution_summary['accounting_complete']}",
        f"combiner_calls={execution_summary['combiner_model_call_count']}",
        f"reviewer_calls={execution_summary['reviewer_model_call_count']}",
        f"escalations={execution_summary['escalation_count']}",
        f"retries={execution_summary['same_tier_retry_count']}",
    )
    print(
        f"  cross_checks={execution_summary['cross_check_count']}",
        f"follow_ups={execution_summary['cross_check_follow_up_count']}",
        f"elapsed={execution_summary['workflow_wall_clock_s']:.2f}s",
        f"total_tokens={total_tokens if total_tokens is not None else 'unknown'}",
    )
    ##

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