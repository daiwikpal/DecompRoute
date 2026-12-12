# DecompRoute
DecompRoute: Evaluating Decomposition-Aware LLM Routing Under Cost and Latency Constraints

DecompRoute decomposes a query into a subtask DAG, routes each subtask to a
model tier, and executes the plan with dependency-aware scheduling. It
records routing decisions, execution results, review outcomes, and usage
accounting for inspection and comparison.

## Components

- `decomposer/`: converts a query into a subtask DAG.
- `router/`: assigns a starting model tier to each subtask.
- `executor/`: executes the DAG with bounded concurrency, supervision,
  retries, escalation, and policy-enabled cross-checking.
- `combiner-mcp/`: provides MCP tools for synthesizing subtask outputs.
  Supports post-execution workflow synthesis and an optional Executor
  integration for eligible multi-parent synthesis nodes.
- `shared_context/`: stores the plan, routing decisions, and execution
  summary in a per-query JSON record.
- `Orchestration.ipynb`: demonstrates the integrated workflow from query
  decomposition through execution and SharedContext persistence.

## Setup

DecompRoute uses one shared Conda environment for all components.

### 1. Create the environment

From the repository root:

```bash
conda env create -f environment.yml
```

### 2. Activate the environment

```bash
conda activate decomproute
```

### 3. Install all project dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The components use mixed source layouts (`decomposer/`, `router/src/`,
`executor/`, and `combiner-mcp/src/`). Set their source roots before using
imports from a terminal:

```bash
export PYTHONPATH="$PWD/decomposer:$PWD/router/src:$PWD/executor:$PWD/combiner-mcp/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

The `Orchestration.ipynb` bootstrap cell configures these paths automatically
and loads `.decomproute.env` when it exists.

The root requirements file installs dependencies for:

- Decomposer
- Router
- Executor
- Combiner

All four components are installed into the same Python environment in editable mode.

### 4. Register the Jupyter kernel

```bash
python -m ipykernel install --user \
    --name decomproute \
    --display-name "DecompRoute"
```

Select the **DecompRoute** kernel when opening `Orchestration.ipynb`.

### 5. Verify installation

```bash
python -m pip check
python scripts/pace/check_imports.py
bash scripts/pace/validate.sh
```

The validation script compiles the source, checks notebook structure and all
component imports, then runs each component's regression suite and the
mocked end-to-end orchestration tests. It does not start Ollama or require a
GPU. The seven Router math-verification cases require the declared
`math-verify` dependency; on a temporary audit machine without that package,
`SKIP_ROUTER_MATH_TESTS=1 bash scripts/pace/validate.sh` skips only those cases.

Verify component imports:

```bash
python -c "
from decomposer import Decomposer
from router import Router
from executor import execute_workflow

print('DecompRoute installation successful!')
"
```

All components share one environment. Individual component virtual environments are not required.

### Ollama and models

The Executor and Combiner use local models through Ollama. Start a
reachable Ollama service and pull the models configured for the
components you intend to run.

For PACE, start an allocated compute job and run the unified installer:

```bash
bash scripts/pace/setup.sh
```

It installs the environment, configures source paths, checks all component
imports, starts Ollama, downloads the configured model tags, and verifies the
Router embedding/checkpoint artifacts. The default is a pinned user-space
Ollama runtime in persistent scratch; set `OLLAMA_MODULE` to a tested PACE
module only when you explicitly want to use one. To repair only Python
dependencies and imports without starting Ollama, use
`bash scripts/pace/setup.sh --python-only`.

See `executor/README.md` for model-tier defaults and execution settings. See
`combiner-mcp/README.md` for the Combiner protocol and model configuration.

## Run the end-to-end pipeline

From the repository root, after completing setup and making the configured
Ollama models available, run:

```bash
python scripts/e2e_pipeline.py --combiner-mode dag
```

This command-line runner decomposes the query, checks the plan, routes its
subtasks with the Router, and executes the workflow through the Executor and
Supervisor. It then runs the selected Combiner mode, processes Router feedback,
and writes a report for the run. The default query checks for the expected
event profits of `200` and `240` and combined profit of `440`.

### Combiner modes

- `--combiner-mode dag` (default): uses the Combiner for an eligible
  multi-parent synthesis node in the task DAG. The generated plan must contain
  such a node for this mode to run.
- `--combiner-mode post`: runs the Combiner once after Executor execution,
  independent of whether the generated DAG contains a synthesis node.
- `--combiner-mode none`: runs without the Combiner, for a baseline comparison.

### Useful options

- `--max-concurrent-nodes 1`: sequential execution (default). Use a higher
  value to allow concurrent execution of independent ready nodes.
- `--query "Your question"`: run a custom query. Custom queries skip the
  built-in numeric assertions unless you provide `--expected-numbers`.
- `--no-router-update`: disable the default Router feedback update.
- `--help`: show all command-line options.

Each run writes a report and stage outputs under `artifacts/e2e/<run-id>/`.
Router updates are saved to a per-run checkpoint; the trained baseline is not
overwritten. See [`scripts/README.md`](scripts/README.md) for the full pipeline
stages and output files, and the component READMEs for input contracts, review
and escalation behavior, concurrency restrictions, and result validation.

## Outputs and comparisons

The orchestration example saves SharedContext records under
`shared_context/runs/` and configures detailed Executor records under
`executor/execution_outputs/workflows/`.

For sequential-versus-concurrent comparisons, reuse the same saved plan
and routing decisions. Keep other execution settings fixed and compare
workflow status, outputs, review state, model-call counts, and recorded
workflow wall-clock time.

