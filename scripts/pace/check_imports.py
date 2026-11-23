#!/usr/bin/env python3
"""Import-only health check for the DecompRoute source tree.

Run after activating the shared Conda environment:
    python scripts/pace/check_imports.py

This configures the mixed source roots and imports project modules without
contacting Ollama, downloading models, or loading the Router checkpoint.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
IMPORT_PATHS = [
    REPO_ROOT / "decomposer",
    REPO_ROOT / "router" / "src",
    REPO_ROOT / "executor",
    REPO_ROOT / "combiner-mcp" / "src",
    REPO_ROOT / "scripts",
    REPO_ROOT,
]
for path in reversed(IMPORT_PATHS):
    value = str(path)
    if value in sys.path:
        sys.path.remove(value)
    sys.path.insert(0, value)

MODULES = [
    "math_verify",
    "decomposer", "decomposer.dag", "decomposer.planner", "decomposer.prompts", "decomposer.schema",
    "router", "router.featurizer", "router.linucb", "router.routing", "router.tiers",
    "warmstart.build_pool", "warmstart.decompose_pool", "warmstart.executor",
    "warmstart.features", "warmstart.fit_bandit", "warmstart.scoring", "warmstart.swap_runs",
    "executor", "execution", "execution.accounting", "execution.agreement",
    "execution.combiner_adapter", "execution.config", "execution.ensemble",
    "execution.escalation", "execution.escalation_policy", "execution.model_client",
    "execution.persistence", "execution.prompts", "execution.records", "execution.reviewer",
    "execution.runner", "execution.supervisor", "execution.workflow_executor",
    "combiner", "combiner.client", "combiner.errors", "combiner.processor", "combiner.schemas",
    "combiner.server", "combiner.synthesis", "combiner.validation",
    "combiner.integrations.executor_adapter", "combiner.tools.classification_tools",
    "combiner.tools.code_tools", "combiner.tools.math_tools", "combiner.tools.qa_tools",
    "shared_context.shared_context", "shared_context.shared_context.store", "e2e_pipeline",
]
PUBLIC_SYMBOLS = [
    ("decomposer", "Decomposer"), ("decomposer", "DecomposerConfig"), ("router", "Router"),
    ("executor", "execute_workflow"), ("executor", "Supervisor"),
    ("combiner.client", "call_combiner_subtask_outputs"),
    ("combiner.client", "call_combiner_executor_workflow"),
    ("shared_context.shared_context", "SharedContext"),
]


def main() -> int:
    failures: list[tuple[str, str]] = []
    print(f"DecompRoute import check: {REPO_ROOT}")
    for name in MODULES:
        try:
            importlib.import_module(name)
            print(f"PASS  module {name}")
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            failures.append((name, detail))
            print(f"FAIL  module {name}: {detail}")
    for module_name, symbol in PUBLIC_SYMBOLS:
        label = f"{module_name}.{symbol}"
        try:
            module = importlib.import_module(module_name)
            getattr(module, symbol)
            print(f"PASS  API    {label}")
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            failures.append((label, detail))
            print(f"FAIL  API    {label}: {detail}")
    print("\n" + "=" * 68)
    if failures:
        print(f"IMPORT CHECK FAILED: {len(failures)} failure(s) across {len(MODULES)} modules and {len(PUBLIC_SYMBOLS)} public APIs.")
        return 1
    print(f"IMPORT CHECK PASSED: {len(MODULES)} modules and {len(PUBLIC_SYMBOLS)} public APIs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
