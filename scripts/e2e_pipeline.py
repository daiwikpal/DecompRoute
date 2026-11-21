#!/usr/bin/env python3
"""Run the complete DecompRoute workflow and write an auditable E2E report.

Examples (from the repository root, with the shared environment and Ollama
service available):

    python scripts/e2e_pipeline.py --combiner-mode dag
    python scripts/e2e_pipeline.py --combiner-mode none
    python scripts/e2e_pipeline.py --combiner-mode post

The DAG mode requires at least one multi-parent synthesis node in the plan.
The post mode invokes the Combiner once after the Executor workflow finishes.
"""
from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import re
import shlex
import shutil
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[1]


def configure_component_import_paths(repo_root: Path = REPO_ROOT) -> list[str]:
    """Add the component source roots needed by the repository's mixed layouts."""
    paths = [
        repo_root / "decomposer",
        repo_root / "router" / "src",
        repo_root / "executor",
        repo_root / "combiner-mcp" / "src",
        repo_root,
    ]
    normalized = [str(path.resolve()) for path in paths if path.is_dir()]
    for value in reversed(normalized):
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
    existing = [value for value in os.environ.get("PYTHONPATH", "").split(os.pathsep) if value]
    os.environ["PYTHONPATH"] = os.pathsep.join(
        normalized + [value for value in existing if value not in normalized]
    )
    return normalized


# Running `python scripts/e2e_pipeline.py` puts scripts/ first on sys.path.
# Configure source roots before any deferred component imports are attempted.
configure_component_import_paths()

DEFAULT_QUERY = (
    "A charity holds two independent fundraising events. "
    "At a bake sale, it sells 45 cakes for $6 each and spends $70 on supplies. "
    "At a car wash, it washes 32 cars for $10 each and spends $80 on supplies. "
    "Calculate the net profit from each event separately, then report "
    "both event profits and the combined net profit."
)
DEFAULT_EXPECTED_NUMBERS = (200.0, 240.0, 440.0)


class PipelineError(RuntimeError):
    """Raised when an E2E stage or one of its required checks fails."""


@dataclass
class PipelineDependencies:
    decomposer_factory: Callable[[], Any]
    router_loader: Callable[..., Any]
    execute_workflow: Callable[..., dict]
    post_combiner: Callable[..., Any]
    router_bandit_dir: Path


def load_runtime_env(path: Path) -> list[str]:
    """Load the generated shell-style runtime file without evaluating shell code."""
    loaded: list[str] = []
    if not path.is_file():
        return loaded

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, separator, raw_value = line.partition("=")
        if not separator:
            continue
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        values = shlex.split(raw_value, posix=True)
        if values:
            os.environ.setdefault(key, values[0])
            loaded.append(key)
    return loaded


def _json_default(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _to_plan_dict(plan: Any) -> dict[str, Any]:
    if hasattr(plan, "model_dump"):
        return plan.model_dump(mode="json")
    if isinstance(plan, Mapping):
        return dict(plan)
    raise TypeError("Decomposer returned a plan that is not a Pydantic model or mapping")


def _task_type(node: Mapping[str, Any]) -> str:
    value = node.get("task_type")
    return str(getattr(value, "value", value)).casefold()


def find_multi_parent_synthesis_nodes(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return DAG nodes that actually dispatch to the in-workflow Combiner."""
    return [
        dict(node)
        for node in plan.get("subtasks", [])
        if _task_type(node) == "synthesis"
        and len(node.get("depends_on") or []) > 1
    ]


def _decision_value(decision: Any, key: str, default: Any = None) -> Any:
    if isinstance(decision, Mapping):
        return decision.get(key, default)
    return getattr(decision, key, default)


def build_router_rewards(
    decisions: Mapping[str, Any],
    feedback: Mapping[str, Any],
    *,
    excluded_subtask_ids: set[str] | None = None,
) -> tuple[dict[str, float], dict[str, str]]:
    """Convert eligible supervisor feedback to existing LinUCB binary rewards.

    The Executor has already attributed feedback to the original Router tier.
    Forced decisions are skipped because Router did not select their arm.
    Confidence is validated and retained in the report but does not replace
    the binary correctness reward used by the current LinUCB implementation.
    """
    rewards: dict[str, float] = {}
    skipped: dict[str, str] = {}
    excluded_subtask_ids = excluded_subtask_ids or set()

    for subtask_id, item in feedback.items():
        if subtask_id in excluded_subtask_ids:
            skipped[subtask_id] = "combiner_synthesis_not_router_tier"
            continue
        decision = decisions.get(subtask_id)
        if decision is None:
            skipped[subtask_id] = "no_matching_router_decision"
            continue
        if bool(_decision_value(decision, "forced", False)):
            skipped[subtask_id] = "forced_router_decision"
            continue
        if not isinstance(item, Mapping):
            skipped[subtask_id] = "feedback_not_an_object"
            continue

        is_correct = item.get("is_correct")
        if type(is_correct) is not bool:
            skipped[subtask_id] = "missing_or_invalid_is_correct"
            continue

        confidence = item.get("confidence")
        if confidence is not None:
            if type(confidence) not in (int, float) or not 0.0 <= float(confidence) <= 1.0:
                skipped[subtask_id] = "invalid_confidence"
                continue

        rewards[subtask_id] = 1.0 if is_correct else 0.0

    return rewards, skipped


def _ollama_api_base(host: str | None = None) -> str:
    value = (host or os.getenv("OLLAMA_HOST") or "127.0.0.1:11434").rstrip("/")
    if not value.startswith(("http://", "https://")):
        value = f"http://{value}"
    return value


def _check_ollama_models(required_models: set[str], *, timeout_s: float = 5.0) -> dict[str, Any]:
    base_url = _ollama_api_base()
    request = urllib.request.Request(f"{base_url}/api/tags", method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise PipelineError(
            f"Could not reach Ollama at {base_url}/api/tags: {exc}. "
            "Start Ollama in the active compute allocation and source .decomproute.env."
        ) from exc

    available = {
        str(item.get("name", ""))
        for item in payload.get("models", [])
        if isinstance(item, Mapping)
    }
    missing = sorted(model for model in required_models if model and model not in available)
    if missing:
        raise PipelineError(
            "Required Ollama model tags are missing: " + ", ".join(missing)
            + ". Run scripts/pace/setup.sh or pull the missing tags with `ollama pull`."
        )
    return {"base_url": base_url, "available_models": sorted(available), "required_models": sorted(required_models)}


def _load_dependencies(args: argparse.Namespace) -> PipelineDependencies:
    # Imports are deferred so helper tests can run without heavyweight runtime
    # dependencies and so the generated .decomproute.env is loaded first.
    from decomposer import Decomposer
    from router import Router
    from router.routing import DEFAULT_BANDIT_DIR
    from executor import execute_workflow
    from combiner.client import call_combiner_executor_workflow

    bandit_dir = Path(args.router_bandit_dir) if args.router_bandit_dir else DEFAULT_BANDIT_DIR
    features_dir = Path(args.router_features_dir) if args.router_features_dir else None
    if not bandit_dir.is_absolute():
        bandit_dir = REPO_ROOT / bandit_dir
    if features_dir is not None and not features_dir.is_absolute():
        features_dir = REPO_ROOT / features_dir
    bandit_dir = bandit_dir.resolve()
    features_dir = features_dir.resolve() if features_dir is not None else None

    def load_router():
        return Router.load(
            bandit_dir=bandit_dir,
            features_dir=features_dir,
            force_large=args.force_large,
        )

    return PipelineDependencies(
        decomposer_factory=Decomposer,
        router_loader=lambda **_: load_router(),
        execute_workflow=execute_workflow,
        post_combiner=call_combiner_executor_workflow,
        router_bandit_dir=bandit_dir,
    )


def _required_model_tags(combiner_mode: str) -> set[str]:
    from decomposer.planner import DecomposerConfig
    from execution.config import (
        MODEL_BY_TIER as EXECUTOR_MODEL_BY_TIER,
        COMBINER_MODEL,
        SUPERVISOR_ENABLED,
        SUPERVISOR_MODEL,
    )
    from router.tiers import MODEL_BY_TIER as ROUTER_MODEL_BY_TIER

    models = {
        DecomposerConfig().model,
        *EXECUTOR_MODEL_BY_TIER.values(),
        *ROUTER_MODEL_BY_TIER.values(),
    }
    if SUPERVISOR_ENABLED:
        models.add(SUPERVISOR_MODEL)
    if combiner_mode != "none":
        models.add(COMBINER_MODEL)
    return {str(model) for model in models if model}


def _copy_router_checkpoint(router: Any, source_bandit_dir: Path, run_dir: Path) -> Path:
    checkpoint_dir = run_dir / "router_checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "linucb.npz"
    router.save(checkpoint_path)

    source_results = source_bandit_dir / "results.json"
    if source_results.is_file():
        shutil.copy2(source_results, checkpoint_dir / "results.json")
    else:
        raise PipelineError(
            f"Cannot save a reloadable Router checkpoint: missing {source_results}."
        )
    return checkpoint_dir


def _extract_numeric_tokens(value: Any) -> set[float]:
    text = json.dumps(value, ensure_ascii=False, default=_json_default)
    return {float(token) for token in re.findall(r"(?<![A-Za-z])\$?(-?\d+(?:\.\d+)?)", text)}


def _expected_number_check(answer: Any, expected: tuple[float, ...]) -> dict[str, Any]:
    found = _extract_numeric_tokens(answer)
    missing = [number for number in expected if number not in found]
    return {"passed": not missing, "expected": list(expected), "found": sorted(found), "missing": missing}


def run_pipeline(
    args: argparse.Namespace,
    *,
    dependencies: PipelineDependencies | None = None,
) -> dict[str, Any]:
    """Run decomposition, routing, execution, optional combining, and feedback."""
    repo_root = REPO_ROOT
    loaded_env_keys = load_runtime_env(repo_root / ".decomproute.env")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    output_root = Path(args.output_dir)
    if not output_root.is_absolute():
        output_root = repo_root / output_root
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    report: dict[str, Any] = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "query": args.query,
        "combiner_mode": args.combiner_mode,
        "max_concurrent_nodes": args.max_concurrent_nodes,
        "runtime_env_keys_loaded": loaded_env_keys,
        "status": "running",
        "checks": {},
    }
    _write_json(run_dir / "report.json", report)

    try:
        deps = dependencies or _load_dependencies(args)

        if not args.skip_model_preflight:
            required_models = _required_model_tags(args.combiner_mode)
            report["ollama_preflight"] = _check_ollama_models(required_models)
        else:
            report["ollama_preflight"] = {"skipped": True}

        # 1. Decompose query into a validated plan.
        decomposer = deps.decomposer_factory()
        decomposition_result = decomposer.decompose(args.query)
        plan_obj = decomposition_result.plan
        plan = _to_plan_dict(plan_obj)
        is_fallback = bool(getattr(plan_obj, "is_fallback", plan.get("is_fallback", False)))
        if is_fallback and not args.allow_fallback_plan:
            raise PipelineError(
                "Decomposer returned its single-node fallback plan. Check the planner model/logs; "
                "rerun with --allow-fallback-plan only if you intentionally want that behavior."
            )
        report["decomposition"] = {
            "is_fallback": is_fallback,
            "repairs": list(getattr(decomposition_result, "repairs", [])),
            "planner_model": getattr(getattr(decomposer, "config", None), "model", os.getenv("DECOMP_MODEL")),
            "call_count": len(getattr(decomposition_result, "calls", [])),
            "prompt_tokens": getattr(decomposition_result, "prompt_tokens", None),
            "completion_tokens": getattr(decomposition_result, "completion_tokens", None),
            "latency_s": getattr(decomposition_result, "latency_s", None),
            "plan": plan,
        }
        _write_json(run_dir / "decomposition.json", report["decomposition"])

        plan_ids = {str(node["id"]) for node in plan.get("subtasks", [])}
        if not plan_ids or plan.get("terminal_id") not in plan_ids:
            raise PipelineError("Decomposer plan is empty or has an invalid terminal_id.")

        combiner_candidates = find_multi_parent_synthesis_nodes(plan)
        report["combiner_candidates"] = [
            {"id": node["id"], "depends_on": node.get("depends_on", []), "description": node.get("description")}
            for node in combiner_candidates
        ]
        if args.combiner_mode == "dag" and not combiner_candidates:
            raise PipelineError(
                "The decomposed plan has no multi-parent synthesis node, so in-DAG Combiner "
                "execution would not be exercised. Use --combiner-mode post for workflow-level "
                "synthesis, or rerun with a query that decomposes into independent branches."
            )

        # 2. Router assigns one tier per subtask. Keep the Decision objects
        # alive: LinUCB needs each original feature vector for online updates.
        router = deps.router_loader(
            bandit_dir=args.router_bandit_dir,
            features_dir=args.router_features_dir,
            force_large=args.force_large,
        )
        decisions = router.route_plan(plan)
        initial_tiers = {sid: decision.tier for sid, decision in decisions.items()}
        if set(initial_tiers) != plan_ids:
            raise PipelineError(
                f"Router decisions cover {sorted(initial_tiers)}, plan contains {sorted(plan_ids)}."
            )
        report["routing"] = {
            "decisions": {sid: decision.to_dict() if hasattr(decision, "to_dict") else dict(decision)
                          for sid, decision in decisions.items()},
            "initial_tiers": initial_tiers,
            "decision_count": len(decisions),
        }
        _write_json(run_dir / "routing.json", report["routing"])

        # 3. Execute the DAG. In-DAG Combiner mode is selected only for
        # multi-parent synthesis nodes by workflow_executor itself.
        workflow_result = deps.execute_workflow(
            plan,
            initial_tiers,
            output_dir=str(run_dir / "executor_runs"),
            stop_on_review=False,
            enable_combiner=(args.combiner_mode == "dag"),
            max_concurrent_nodes=args.max_concurrent_nodes,
        )
        report["workflow"] = workflow_result
        _write_json(run_dir / "workflow_result.json", workflow_result)

        combiner_result = None
        if args.combiner_mode == "dag":
            executed_combiner_nodes = [
                node_id
                for node_id, result in workflow_result.get("node_results", {}).items()
                if result.get("execution_route") == "combiner"
            ]
            if not executed_combiner_nodes:
                raise PipelineError(
                    "The plan contained a Combiner candidate, but no node completed through the Combiner route."
                )
            report["combiner"] = {
                "mode": "dag",
                "status": "succeeded",
                "executed_node_ids": executed_combiner_nodes,
                "model_call_count": workflow_result.get("execution_summary", {}).get("combiner_model_call_count"),
            }
        elif args.combiner_mode == "post":
            result = deps.post_combiner(
                plan,
                workflow_result,
                allow_partial=args.allow_partial_combiner,
            )
            combiner_result = asyncio.run(result) if inspect.isawaitable(result) else result
            report["combiner_result"] = combiner_result
            if combiner_result.get("status") != "succeeded":
                raise PipelineError(
                    f"Post-workflow Combiner returned status={combiner_result.get('status')!r}: "
                    f"{combiner_result.get('error', 'no error details')}"
                )
            report["combiner"] = {"mode": "post", "status": "succeeded"}
            _write_json(run_dir / "combiner_result.json", combiner_result)
        else:
            report["combiner"] = {"mode": "none", "status": "not_requested"}

        # 4. Apply Supervisor feedback to the already-selected Router arms.
        # This uses the Router's existing update API; it does not change the
        # Router implementation or overwrite its trained baseline checkpoint.
        feedback = workflow_result.get("router_feedback", {})
        if not isinstance(feedback, Mapping):
            raise PipelineError("workflow_result.router_feedback must be a mapping keyed by subtask ID.")
        combiner_excluded_ids = {
            node_id
            for node_id, node_result in workflow_result.get("node_results", {}).items()
            if node_result.get("execution_route") == "combiner"
        }
        rewards, skipped_feedback = build_router_rewards(
            decisions,
            feedback,
            excluded_subtask_ids=combiner_excluded_ids,
        )
        report["router_feedback"] = {
            "feedback": dict(feedback),
            "rewards": rewards,
            "skipped": skipped_feedback,
            "received_count": len(feedback),
            "updated_decision_count": len(rewards),
        }
        _write_json(run_dir / "router_feedback.json", report["router_feedback"])

        if args.update_router and rewards:
            router.update(decisions, rewards)
            checkpoint_dir = _copy_router_checkpoint(
                router,
                Path(deps.router_bandit_dir),
                run_dir,
            )
            report["router_update"] = {
                "updated": True,
                "checkpoint_dir": str(checkpoint_dir),
                "checkpoint_file": str(checkpoint_dir / "linucb.npz"),
                "reward_count": len(rewards),
                "baseline_overwritten": False,
            }
        else:
            report["router_update"] = {
                "updated": False,
                "reason": (
                    "router_update_disabled" if not args.update_router
                    else "no_eligible_supervisor_feedback"
                ),
                "baseline_overwritten": False,
            }

        # 5. Explicit quality checks. A workflow can be technically complete
        # while retaining needs_review=True; report these separately.
        workflow_succeeded = workflow_result.get("status") == "succeeded"
        report["checks"]["workflow_succeeded"] = workflow_succeeded
        execution_summary = workflow_result.get("execution_summary", {})
        execution_records = workflow_result.get("executions", [])
        reviewer_model_call_count = execution_summary.get(
            "reviewer_model_call_count",
            sum(record.get("tier") == "reviewer" for record in execution_records),
        )
        reviewer_success_count = execution_summary.get(
            "reviewer_model_success_count",
            sum(
                record.get("tier") == "reviewer" and record.get("status") == "succeeded"
                for record in execution_records
            ),
        )
        supervisor_enabled = os.getenv("SUPERVISOR_ENABLED", "true").strip().casefold() not in {
            "0", "false", "no", "off"
        }
        report["checks"]["reviewer_model_calls"] = {
            "count": reviewer_model_call_count,
            "successful_count": reviewer_success_count,
            "required": supervisor_enabled,
            "passed": (reviewer_success_count > 0) if supervisor_enabled else True,
        }
        report["checks"]["combiner_exercised"] = (
            bool(report["combiner"].get("executed_node_ids"))
            if args.combiner_mode == "dag"
            else report["combiner"].get("status") == "succeeded"
            if args.combiner_mode == "post"
            else True
        )
        if args.expected_numbers is None:
            expected_numbers = (
                DEFAULT_EXPECTED_NUMBERS if args.query == DEFAULT_QUERY else ()
            )
        else:
            expected_numbers = tuple(args.expected_numbers)
        if expected_numbers:
            answer_to_check = (
                combiner_result.get("answer")
                if combiner_result is not None
                else workflow_result.get("final_answer")
            )
            report["checks"]["expected_numbers"] = _expected_number_check(
                answer_to_check,
                expected_numbers,
            )
        else:
            report["checks"]["expected_numbers"] = {"passed": None, "skipped": True}

        needs_review = bool(workflow_result.get("needs_review"))
        report["checks"]["needs_review"] = needs_review
        if args.fail_on_review_needed:
            report["checks"]["review_gate"] = {"passed": not needs_review}
        else:
            report["checks"]["review_gate"] = {"passed": True, "warning": needs_review}

        required_checks = [
            report["checks"]["workflow_succeeded"],
            report["checks"]["reviewer_model_calls"]["passed"],
            report["checks"]["combiner_exercised"],
            report["checks"]["review_gate"]["passed"],
        ]
        if report["checks"]["expected_numbers"].get("passed") is not None:
            required_checks.append(report["checks"]["expected_numbers"]["passed"])
        report["status"] = "passed" if all(required_checks) else "failed"
        report["output_dir"] = str(run_dir)
        _write_json(run_dir / "report.json", report)

        if report["status"] != "passed":
            raise PipelineError(f"E2E quality checks failed. See {run_dir / 'report.json'}.")
        return report

    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["output_dir"] = str(run_dir)
        _write_json(run_dir / "report.json", report)
        if isinstance(exc, PipelineError):
            raise
        raise PipelineError(f"E2E pipeline failed: {type(exc).__name__}: {exc}. See {run_dir / 'report.json'}.") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run DecompRoute end to end: Decomposer → Router → Executor/Supervisor → Combiner → Router feedback."
    )
    parser.add_argument("--query", default=DEFAULT_QUERY, help="Query to decompose and execute.")
    parser.add_argument("--combiner-mode", choices=("none", "dag", "post"), default="dag")
    parser.add_argument("--max-concurrent-nodes", type=int, default=1)
    parser.add_argument("--output-dir", default="artifacts/e2e")
    parser.add_argument("--router-bandit-dir", default=None)
    parser.add_argument("--router-features-dir", default=None)
    parser.add_argument("--force-large", nargs="*", default=[])
    parser.add_argument(
        "--expected-numbers", type=float, nargs="*", default=None,
        help="Optional numeric assertions. Defaults to 200, 240, 440 for the built-in charity query.",
    )
    parser.add_argument("--allow-partial-combiner", action="store_true")
    parser.add_argument("--allow-fallback-plan", action="store_true")
    parser.add_argument("--skip-model-preflight", action="store_true")
    parser.add_argument("--no-router-update", dest="update_router", action="store_false")
    parser.set_defaults(update_router=True)
    parser.add_argument("--fail-on-review-needed", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_concurrent_nodes < 1:
        parser.error("--max-concurrent-nodes must be >= 1")
    if args.force_large and set(args.force_large) - {"first", "terminal"}:
        parser.error("--force-large accepts only 'first' and/or 'terminal'")

    try:
        report = run_pipeline(args)
    except PipelineError as exc:
        print(f"\n[DecompRoute E2E FAILED] {exc}", file=sys.stderr)
        return 1

    print("\n[DecompRoute E2E PASSED]")
    print("Run:", report["run_id"])
    print("Final answer:", report["workflow"].get("final_answer"))
    print("Router feedback:", report["router_feedback"]["received_count"])
    print("Router updated:", report["router_update"]["updated"])
    print("Report:", Path(report["output_dir"]) / "report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
