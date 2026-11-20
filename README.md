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
```

Verify component imports:

```bash
python -c "
from decomposer.decomposer import Decomposer
from router import Router
from executor.executor import execute_workflow

print('DecompRoute installation successful!')
"
```

All components share one environment. Individual component virtual environments are not required.

### Ollama and models

The Executor and Combiner use local models through Ollama. Start a
reachable Ollama service and pull the models configured for the
components you intend to run.

See `executor/README.md` for model-tier defaults, environment variables,
and PACE setup. See `combiner-mcp/README.md` for Combiner installation and
model configuration.

## Run the integrated example

Open `Orchestration.ipynb` with the repository root as its working
directory and run its cells in order.

The notebook:

1. Decomposes a query and saves the plan in SharedContext.
2. Routes the saved subtasks and records their starting tiers.
3. Executes the saved plan with the selected concurrency and Combiner
   settings.
4. Records the execution summary in the same SharedContext record.

### Execution options

- `max_concurrent_nodes=1`: sequential execution; this is the default.
- `max_concurrent_nodes=2` or higher: bounded concurrent execution of
  nodes whose dependencies have succeeded.
- `enable_combiner=True`: routes eligible multi-parent synthesis nodes
  through the Executor's Combiner integration. This option defaults to
  `False`, and a plan without eligible nodes will not exercise the route.

See the component READMEs for input contracts, review and escalation
behavior, concurrency restrictions, and result validation.

## Outputs and comparisons

The orchestration example saves SharedContext records under
`shared_context/runs/` and configures detailed Executor records under
`executor/execution_outputs/workflows/`.

For sequential-versus-concurrent comparisons, reuse the same saved plan
and routing decisions. Keep other execution settings fixed and compare
workflow status, outputs, review state, model-call counts, and recorded
workflow wall-clock time.

