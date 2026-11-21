#!/usr/bin/env bash
# Run the complete offline validation suite from any working directory.
# This checks syntax, import paths, notebook structure, package APIs, and tests.
# It does not start Ollama, download models, or require a GPU.

set -Eeuo pipefail
IFS=$'\n\t'

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

log() { printf '\n[DecompRoute validation] %s\n' "$*"; }

log "Compiling Python source"
python -m compileall -q decomposer router executor combiner-mcp shared_context scripts

log "Checking shell syntax"
bash -n scripts/pace/setup.sh scripts/pace/validate.sh router/scripts/pace/*.sbatch

log "Validating notebooks and compiling code cells"
python - <<'PY'
import ast
from pathlib import Path
import nbformat
from IPython.core.interactiveshell import InteractiveShell

shell = InteractiveShell.instance()
notebooks = sorted(
    path for path in Path(".").rglob("*.ipynb")
    if ".ipynb_checkpoints" not in path.parts
)
for path in notebooks:
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            # Convert IPython magics before compiling; regular compile() does
            # not understand notebook syntax such as %load_ext or !commands.
            source = shell.transform_cell(cell.source)
            compile(
                source,
                f"{path}#cell{index}",
                "exec",
                flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT,
            )
    print(f"PASS  {path} ({len(notebook.cells)} cells)")
PY

log "Checking component and integration imports"
python scripts/pace/check_imports.py

log "Running Decomposer tests"
(cd decomposer && python -m pytest -q)

log "Running Router tests"
if [[ "${SKIP_ROUTER_MATH_TESTS:-0}" == "1" ]]; then
    echo "Skipping only math-verify parameter cases (SKIP_ROUTER_MATH_TESTS=1)."
    (cd router && python -m pytest -q -k 'not math')
else
    (cd router && python -m pytest -q)
fi

log "Running Executor tests"
(cd executor && python -m pytest -q)

log "Running Combiner tests"
(cd combiner-mcp && python -m pytest -q)

log "Running SharedContext tests"
(cd shared_context && python -m pytest -q)

log "Running end-to-end orchestration tests (mock model calls; no Ollama required)"
python -m pytest -q scripts/tests

log "Validating CLI and runtime model configuration"
python scripts/e2e_pipeline.py --help >/dev/null

printf '\n============================================================\n'
printf 'DecompRoute validation completed successfully.\n'
printf 'No live model inference was run by this script.\n'
printf '============================================================\n'
