# DecompRoute - Executor

DecompRoute executes a query after it has been decomposed into a directed acyclic graph (DAG) of subtasks. Each subtask is routed to a model tier, receives the outputs of its direct dependencies, and returns a typed result. The executor can escalate uncertain or failed work, compare critical results, and save detailed JSON records for inspection.

## Folder layout

```text
CS_6220_DecompRoute/
└── executor/
    ├── README.md
    ├── requirements.txt
    ├── executor.py
    ├── Orchestration.ipynb
    ├── 00_PACE_environment_and_model_serving.ipynb
    ├── execution/
    │   ├── __init__.py
    │   ├── accounting.py
    │   ├── agreement.py
    │   ├── config.py
    │   ├── ensemble.py
    │   ├── escalation.py
    │   ├── model_client.py
    │   ├── persistence.py
    │   ├── prompts.py
    │   ├── records.py
    │   ├── runner.py
    │   └── workflow_executor.py
    └── execution_outputs/
        └── workflows/
            └── <run-id>/
                ├── final_answer.json
                ├── workflow_summary.json
                └── subtasks/
                    └── <subtask-records>.json
```

`execution_outputs/workflows/` contains sample runs; each new run gets its own `<run-id>` directory. Model weights are stored outside the project in the directory configured by `OLLAMA_MODELS`. The orchestration notebook reads its decomposition from `decomposer/outputs/decompositions.jsonl` relative to the notebook working directory.
## Project contents

| Path | Purpose |
| --- | --- |
| `executor.py` | Public entry point. Exports `execute_workflow`, `execute_node`, `execute_with_escalation`, and `call_model`. |
| `execution/` | Executor package: workflow scheduling, prompt and input validation, Ollama calls, response parsing, escalation, ensemble voting, result comparison, usage accounting, and JSON persistence. |
| `Orchestration.ipynb` | End-to-end example. Loads a decomposition JSONL file, assigns starting tiers to subtasks, executes the workflow, and displays its status and final answer. Includes a commented branching arithmetic example. |
| `00_PACE_environment_and_model_serving.ipynb` | PACE setup notebook. Checks the compute environment, configures a persistent Ollama model store, starts a local Ollama service, and pulls the configured models. |
| `requirements.txt` | Python dependencies: the Ollama client, plus pandas and Hugging Face datasets for analysis workflows. |
| `execution_outputs/` | Example workflow output records already produced by the executor. New workflow results are saved here by the orchestration example. |

## Models and routing

The executor calls local models through Ollama. The default model tags are:

| Tier | Default Ollama model | Ensemble weight |
| --- | --- | ---: |
| `small` | `qwen3:4b-q4_K_M` | 1.0 |
| `medium` | `qwen3:14b-q4_K_M` | 2.0 |
| `large` | `qwen3:32b-q4_K_M` | 3.0 |

An `ensemble` runs all three tiers, groups equivalent answers, and chooses the group with the highest weighted confidence support. When text answers differ in wording, a small-tier Qwen3 call attempts semantic grouping; if that grouping fails, exact text grouping is used. The selected answer and each candidate call are recorded.

Model tags can be changed with `OLLAMA_SMALL_MODEL`, `OLLAMA_MEDIUM_MODEL`, and `OLLAMA_LARGE_MODEL`. Ensemble weights can be set with `ENSEMBLE_SMALL_WEIGHT`, `ENSEMBLE_MEDIUM_WEIGHT`, and `ENSEMBLE_LARGE_WEIGHT`. Generation defaults are temperature `0.0`, maximum output `2048` tokens, and context size `8192`; these can be configured with `GENERATION_TEMPERATURE`, `GENERATION_MAX_TOKENS`, and `GENERATION_NUM_CTX`.

## Workflow

1. A decomposition provides the original query, subtask list, dependency edges, terminal subtask, typed inputs, and impact levels.
2. `execute_workflow` validates subtask IDs, dependencies, impact values, and starting routes, and checks the graph for cycles before making model calls.
3. Subtasks run in topological order. Each subtask receives its description and only its declared direct-parent outputs. Input types are checked before the model is called.
4. The assigned tier generates a structured JSON response with `result` and self-reported `confidence`. Supported result types are `number`, `text`, `label`, `code`, `list`, and `boolean`.
5. Failed calls or low-confidence results can escalate through higher tiers. Confidence below `0.55` is considered low by default. For high-impact work, escalation can continue through `small` → `medium` → `large` → `ensemble`; low-impact work advances from small to medium. Very-high-impact results at or above `0.90` confidence receive a higher-tier cross-check when available.
6. Once the terminal subtask succeeds, its result becomes the workflow final answer. The run summary includes node outputs, attempts, status, review flags, errors, call counts, token usage when available, and timings.

Confidence comes from the model response unless a supervisor callback is supplied through the Python API. It is a model-reported estimate and can be compared with correctness on an evaluation set before relying on it for routing decisions.

## Setup

### 1. Prepare the Python environment

Use Python 3.10 or newer, then install the requirements in the same environment that will run Jupyter or the executor:

```bash
python -m pip install -r requirements.txt
```

The runtime requires the `ollama` Python client. `pandas` and `datasets` support optional data analysis and are not needed for a basic model call.

### 2. Prepare Ollama and model storage

For the included PACE workflow, request a GPU-backed compute session and use the same allocated node for Jupyter and Ollama. Choose a persistent directory with sufficient space for the three model downloads, then run `00_PACE_environment_and_model_serving.ipynb` from top to bottom. The notebook sets `OLLAMA_MODELS`, checks that Ollama is available, starts the local service, and pulls the configured small, medium, and large models.

Model files live in the directory selected by `OLLAMA_MODELS`, outside this project folder. On a non-PACE machine, install Ollama for that operating system, start its service, and pull each configured model with `ollama pull <model-tag>`. Confirm the Ollama service is reachable from the Python environment.

Useful connection settings:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_HOST` | `127.0.0.1:11434` | Ollama API address. |
| `OLLAMA_TIMEOUT_S` | `300` | Per-request timeout. |
| `OLLAMA_MODELS` | Ollama's own default | Directory for model weights; the PACE notebook asks you to choose this explicitly. |

### 3. Provide a decomposition

`Orchestration.ipynb` expects a JSON Lines file at `decomposer/outputs/decompositions.jsonl`, relative to the notebook's working directory. Each non-empty line should be a decomposition object; the example loads the first one. The decomposer directory and file are an input to this executor workflow.

The decomposition object needs:

- `query`: original user query.
- `subtasks`: list of nodes, each with a unique `id`, `description`, `output_type`, `depends_on`, `inputs`, and `impact_level` (`low`, `high`, or `very_high`). Planner metadata such as `task_type`, `complexity`, and `output_name` may also be included.
- Each `inputs` entry maps a direct dependency using `from_id`, `name`, and `type`. The input type must match the output type of that parent.
- `terminal_id`: ID of the subtask whose output is the final answer.

Set `INITIAL_TIERS` in the notebook to provide one starting route for every node. Valid routes are `small`, `medium`, `large`, and `ensemble`.

## Run the example

1. Open `Orchestration.ipynb` with its working directory set to the project folder.
2. Run the setup cells in order. The first cell loads the decomposition; the next defines `INITIAL_TIERS`.
3. Run the execution cell. It calls `execute_workflow` and prints the workflow status, final answer, review state, and any error.

You can also call the workflow from Python:

```python
from executor import execute_workflow

workflow_result = execute_workflow(
    decomposition,
    initial_tiers,
    output_dir="execution_outputs/workflows",
    stop_on_review=False,
)
print(workflow_result["final_answer"])
```

## Where to find results

The orchestration notebook writes each run to a uniquely named directory under `execution_outputs/workflows/`. The name begins with a shortened, normalized query and ends with a unique run identifier. Each completed run contains:

- `final_answer.json`: final answer, workflow status, terminal node, review state, and subtask outputs.
- `workflow_summary.json`: full run summary, including node-level attempts, model executions, usage accounting, and output references.
- `subtasks/`: per-subtask and escalation records saved as JSON files.

The notebook also retains the returned result in `workflow_result`. Its `final_answer`, `status`, `needs_review`, `error`, and `final_answer_file` fields are useful for quick inspection. A single-node execution writes JSON logs directly beneath its `output_dir` (default `execution_outputs/`).

## Runtime configuration and notes

Additional settings are defined in `execution/config.py`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `LOW_CONFIDENCE_THRESHOLD` | `0.55` | Confidence below this value can trigger escalation. |
| `HIGH_CONFIDENCE_THRESHOLD` | `0.90` | Very-high-impact results at or above this value can receive a cross-check. |

Ollama responses are constrained to a JSON schema and checked against the requested result type. Per-call records include model tag, tier, latency, status, and token counts when provided by Ollama. Failed model calls and workflow errors are retained in the output records to support debugging.

For PACE GPU or memory issues, check the allocated GPU and available memory, verify that `OLLAMA_MODELS` points to persistent storage with enough quota, and consider lowering `GENERATION_NUM_CTX`. The large model has the highest GPU memory requirement. The setup notebook includes PACE and Ollama references.

