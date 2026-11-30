# DecompRoute - Executor

DecompRoute executes a query after it has been decomposed into a directed acyclic graph (DAG) of subtasks. Each subtask is routed to a model tier, receives the outputs of its direct dependencies, and returns a typed result. The executor supports bounded, dependency-aware threaded execution, with sequential execution as the default. It can escalate uncertain or failed work, compare critical results, and save detailed JSON records for inspection.

## Folder layout

```text
DecompRoute/
└── executor/
    ├── README.md
    ├── requirements.txt
    ├── Evaluations
    │   ├── analysis
    │   ├── benchmark_runs
    │   │   └── <run-name>/
    │   │       ├── results.jsonl
    │   │       ├── calls.jsonl
    │   │       ├── eval_summary.csv
    │   │       └── run.log
    │   ├── evaluate.py
    │   ├── Evaluation_Script.ipynb
    │   ├── ollama_meter.py
    │   ├── run_benchmark.py
    ├── executor.py
    ├── 00_PACE_environment_and_model_serving.ipynb
    ├── tests/
    ├── execution/
    │   ├── __init__.py
    │   ├── accounting.py
    │   ├── agreement.py
    │   ├── combiner_adapter.py
    │   ├── config.py
    │   ├── ensemble.py
    │   ├── escalation.py
    │   ├── escalation_policy.py
    │   ├── model_client.py
    │   ├── persistence.py
    │   ├── prompts.py
    │   ├── records.py
    │   ├── reviewer.py
    │   ├── runner.py
    │   ├── supervisor.py
    │   └── workflow_executor.py
    └── execution_outputs/
        └── workflows/
            └── <run-id>/
                ├── final_answer.json
                ├── workflow_summary.json
                └── subtasks/
                    └── <subtask-records>.json
```

`execution_outputs/workflows/` contains sample runs; each new saved run gets its own `<run-id>` directory. Model weights are stored outside the project in the directory configured by `OLLAMA_MODELS`. The repository-level `Orchestration.ipynb` demonstrates plan generation, routing, and execution using SharedContext.

## Project contents

| Path | Purpose |
| --- | --- |
| `executor.py` | Public entry point. Exports `execute_workflow`, `execute_node`, `execute_with_escalation`, and `call_model`. |
| `execution/` | Executor package: dependency-aware threaded workflow scheduling, prompt and input validation, Ollama calls, response parsing, supervisor review, dynamic escalation policy, ensemble voting, result comparison, combiner request/response adaptation, result-schema validation, usage accounting, and JSON persistence. |
| `00_PACE_environment_and_model_serving.ipynb` | Diagnostics-only notebook for checking the active PACE allocation, runtime configuration, Ollama API, and installed model tags. Use the repository-level `scripts/pace/setup.sh` to install Ollama and pull models. |
| `requirements.txt` | Runtime and analysis dependencies: the Ollama client, jsonschema for result-schema validation, and pandas and Hugging Face datasets for optional analysis workflows. |
| `execution_outputs/` | Example workflow output records already produced by the executor. New workflow results are saved here by the orchestration example. |
| `tests/` | Executor regression tests covering escalation, policy, review, supervision, workflow integration, and optional combiner integration. Run with pytest. |
| `Evaluations/` | Benchmark runner, Ollama call metering, run scoring, and the notebook that produces result tables and images. Raw runs are saved in `benchmark_runs/` and derived outputs in `analysis/`. |

## Models and routing

The executor calls local models through Ollama. The default model tags are:

| Tier | Default Ollama model | Ensemble weight |
| --- | --- | ---: |
| `small` | `qwen3:4b-q4_K_M` | 1.0 |
| `medium` | `qwen3:14b-q4_K_M` | 2.0 |
| `large` | `qwen3:32b-q4_K_M` | 3.0 |

An `ensemble` runs all three tiers, groups equivalent answers, and chooses the group with the highest weighted confidence support. When text answers differ in wording, a small-tier Qwen3 call attempts semantic grouping; if that grouping fails, exact text grouping is used. The selected answer and each candidate call are recorded.

These are the code defaults. The root `scripts/pace/models.env` overrides them on PACE with `qwen3:1.7b`, `qwen3:4b-instruct`, and `qwen3:8b` for the 16 GB V100 configuration. Model tags can be changed with `OLLAMA_SMALL_MODEL`, `OLLAMA_MEDIUM_MODEL`, and `OLLAMA_LARGE_MODEL`. Ensemble weights can be set with `ENSEMBLE_SMALL_WEIGHT`, `ENSEMBLE_MEDIUM_WEIGHT`, and `ENSEMBLE_LARGE_WEIGHT`. Generation defaults are temperature `0.0`, maximum output `2048` tokens, and context size `8192`; these can be configured with `GENERATION_TEMPERATURE`, `GENERATION_MAX_TOKENS`, and `GENERATION_NUM_CTX`.

## Workflow

1. A decomposition provides the original query, subtask list, dependency edges, terminal subtask, typed inputs, and impact levels.
2. `execute_workflow` validates subtask IDs, dependencies, impact values, and starting routes, and checks the graph for cycles before making model calls.
3. Subtasks are scheduled when all their declared dependencies have succeeded. By default, one node executes at a time. Setting `max_concurrent_nodes` above 1 allows independent nodes to execute concurrently, up to the configured limit. Each subtask receives only its declared direct-parent outputs, and input types are checked before the model is called. Submission and result-collection order can differ from the order of nodes in the decomposition.
4. The assigned tier generates a structured JSON response with `result` and self-reported `confidence`. Supported result types are `number`, `text`, `label`, `code`, `list`, and `boolean`.
5. The Supervisor applies deterministic output-contract checks and then calls an Ollama-backed semantic Reviewer. The Reviewer uses `SUPERVISOR_MODEL` (default `gemma4:12b`), independently of the Combiner's `COMBINER_MODEL` (default `qwen3:4b-instruct`). The Reviewer returns `pass`, `fail`, or `uncertain`; reviewer calls are included in execution logs and model-call accounting. A reviewer outage or malformed response becomes an uncertain review, never an automatic pass.
6. The escalation policy is resolved from `impact_level` and optional per-node overrides. The starting tier assigned by the Router is never reduced. Default caps are `low: small → medium`, `high: up to large`, and `very_high: up to ensemble`. Low-confidence candidates can escalate; explicit supervisor rejection or uncertainty can also escalate. Transient connection/time-out failures get one same-tier retry rather than immediately consuming a larger model tier.
7. Policy-enabled cross-checks can execute a higher-tier candidate when the trigger confidence meets `HIGH_CONFIDENCE_THRESHOLD` and policy and budgets permit. After a completed supervisor `pass`, the trigger uses supervisor confidence. Candidate confidence is used only when review is not required and supervision is skipped or not configured. Agreement is consistency evidence, not proof of correctness. A higher-tier answer is not selected merely because its model is larger; an explicit supervisor pass can approve it. Otherwise, eligible disagreements can receive one follow-up tier, subject to policy and budgets, with unresolved concerns marked for review.
8. Every node is subject to attempt, model-call, same-tier-retry, and wall-clock budgets. The run summary records the resolved policy, reviewer status/verdict, separate candidate and reviewer confidence values, escalation decisions, cross-checks, usage, and timings.
9. A completed, conclusive Supervisor review exposes `router_feedback` with exactly two fields: `confidence` and `is_correct`. `is_correct` is `true` for a `pass` verdict and `false` for a `fail` verdict. An uncertain, skipped, unavailable, or errored review produces no feedback. A deterministic output-contract failure produces `is_correct: false` with `confidence: null`, because semantic confidence was not generated.

The node result's `router_feedback` is selected from the first conclusive review of the Router-assigned tier. A same-tier retry may supply it; a later escalated tier or cross-check cannot be credited to the original Router decision. Combiner synthesis nodes do not produce tier-routing feedback because the Combiner is not executing the Router-selected model tier. The workflow result exposes available feedback in `workflow_result["router_feedback"]`, keyed by subtask ID. This is an output contract for the next Router integration step; the workflow does not update the Router automatically yet.

Model confidence is a self-reported estimate. Reviewer confidence estimates how likely the candidate is to be correct given the supplied evidence; it is not a calibrated probability. It is recorded separately and is never substituted for or averaged with candidate confidence.

## Setup

### 1. Prepare the shared Python environment

Use the single Conda environment and root installation instructions in the repository-level README. From the repository root, activate `decomproute` and install with `python -m pip install -r requirements.txt`. Do not create a separate Executor environment.

### 2. Prepare Ollama and model storage

On PACE, request a GPU-backed compute allocation and run `bash scripts/pace/setup.sh` from the repository root on the allocated compute node. The installer configures the shared Python paths, installs the user-space Ollama runtime in persistent scratch by default, starts the local service, pulls all unique configured model tags, and verifies inference and the Router embedding/checkpoint artifacts. It writes `.decomproute.env` for later terminal and notebook sessions.

`00_PACE_environment_and_model_serving.ipynb` is diagnostics-only; it does not install Ollama, start the daemon, or download models. Use it to inspect the active allocation and confirm the configured service and model tags.

On a non-PACE machine, install Ollama for that operating system, start its service, pull the tags from `scripts/pace/models.env` (or your overrides), and confirm that the service is reachable from the Python environment.

Useful connection settings:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_HOST` | `127.0.0.1:11434` | Ollama API address. |
| `OLLAMA_TIMEOUT_S` | `300` | Per-request timeout. |
| `OLLAMA_MODELS` | set by the PACE setup script | Persistent directory for model weights; configured under `DECOMPROUTE_DATA_DIR` in scratch. |


## Usage

### End-to-end orchestration

The repository-level `Orchestration.ipynb`, located outside `executor/`, demonstrates the integrated Decomposer → Router → Executor workflow. It generates a plan, records routing decisions in SharedContext, executes the workflow, and saves the execution summary.

Run that notebook from the repository root. See its cells for the complete orchestration example.

### Executor inputs

`execute_workflow()` accepts a decomposition and a mapping of subtask IDs to starting model tiers.

The decomposition contains:

- `query`: the original query.
- `subtasks`: nodes with unique `id` values, a `description`, an `output_type`, `depends_on`, `inputs`, and an `impact_level` of `low`, `high`, or `very_high`.
- `terminal_id`: the ID of the node whose output supplies the final answer.

Each `depends_on` list identifies direct dependencies. Each `inputs` entry references a direct dependency through `from_id` and supplies its input `name` and `type`. The input type must match the referenced parent’s output type.

Optional node metadata includes `task_type`, `complexity`, `output_name`, and `result_schema`.

The starting-tier mapping must provide a route for every node. Supported routes are `small`, `medium` and `large`.

### Direct executor usage

From the repository root, pass an existing decomposition and a mapping of subtask IDs to starting tiers:

```python
from executor import execute_workflow

workflow_result = execute_workflow(
    decomposition,
    initial_tiers,
    output_dir="executor/execution_outputs/workflows",
    stop_on_review=False,
    max_concurrent_nodes=2,
    enable_combiner=False,
    include_query_context="all",         # "none", "terminal", or "all"
)

print("Status:", workflow_result["status"])
print("Needs review:", workflow_result["needs_review"])
print("Error:", workflow_result["error"])
print("Final answer:", workflow_result["final_answer"])
```

`decomposition` must follow the input format described above. `initial_tiers` must provide one starting route for every subtask.

Omit `max_concurrent_nodes`, or set it to `1`, for sequential execution. Leave `supervisor` and `escalation_policy` unset in concurrent mode; each ordinary node execution constructs its own default instances.

See “Optional combiner route” for its behavior and current limitations.


## Concurrent execution

`max_concurrent_nodes` sets the maximum number of submitted, unfinished workflow-node executions. It must be a positive integer; booleans are not accepted. The default is `1`.

Only nodes whose dependencies have succeeded become eligible for submission. Increasing the limit does not allow dependent nodes to run early, and a workflow with no independent branches may receive no benefit from a higher limit.

For example:

```text
a → b ─┐
        ├→ e
c → d ─┘
```

With `max_concurrent_nodes=2`, the two branches can make progress concurrently. Node `e` waits until both `b` and `d` succeed.

### Restrictions and stopping behavior

- Concurrent execution supports supervision and escalation through per-node default instances. Leave `supervisor` and `escalation_policy` unset, or pass `None`, when `max_concurrent_nodes > 1`. Explicitly supplied instances are rejected because sharing them across workers has not been verified as thread-safe.
- The concurrency limit applies to workflow-node executions, not to the total number of underlying model calls. A node can perform candidate calls, review, retries, escalation, or cross-checking.
- A node failure stops further submissions across the workflow, including independent branches that have not yet been submitted.
- With `stop_on_review=True`, a successful node requiring review also stops further submissions.
- Already-submitted work is allowed to finish, and its results are collected. Stopping does not cancel in-flight model requests.
- With `stop_on_review=False`, a successful node requiring review can still supply its output to downstream nodes. The workflow retains `needs_review=True`.

### Ordering fields

- `execution_order`: a valid topological ordering of the plan, not an execution-time trace.
- `submitted_order`: the order in which nodes were submitted.
- `completion_order`: the order in which completed futures were collected. When several are available together, they are processed in stable topological order; this is not necessarily their exact finish order.
- `unexecuted_node_ids`: nodes that were never submitted.
- `exception_node_ids`: nodes whose worker raised an exception.

Use the same saved decomposition and routes when comparing sequential and concurrent runs. Compare statuses, outputs, and recorded model calls as well as elapsed time. A configured limit above 1 does not by itself prove that a particular run contained overlapping execution.

## Optional combiner route

`enable_combiner` defaults to `False`. When enabled, nodes with `task_type="synthesis"` and more than one dependency are routed through `execute_combiner_node()`. Other nodes continue through the ordinary executor.

The combiner receives resolved node inputs, direct-parent outputs, parent execution results, and the original query.

Keep this route disabled in normal orchestration until live-model result-contract behavior has been validated. Passing integration and schema tests does not by itself establish answer correctness.

Disabling this route does not disable the semantic Reviewer. The Reviewer uses `SUPERVISOR_MODEL` (default `gemma4:12b`), independently of the Combiner model.


## Where to find results

The executor writes each run to a uniquely named directory under `execution_outputs/workflows/`. The name begins with a shortened, normalized query and ends with a unique run identifier. Each completed run contains:

- `final_answer.json`: final answer, workflow status, terminal node, review state, and subtask outputs.
- `workflow_summary.json`: full run summary, including node-level attempts, model executions, usage accounting, and output references.
- `subtasks/`: per-subtask and escalation records saved as JSON files.

The example stores the returned result dictionary in `workflow_result`. Its `final_answer`, `status`, `needs_review`, `error`, and `final_answer_file` fields are useful for quick inspection. A single-node execution writes JSON logs directly beneath its `output_dir` (default `execution_outputs/`).

The returned workflow summary also records `max_concurrent_nodes`, `combiner_enabled`, submission and collection orders, unexecuted nodes, and nodes that raised exceptions.

`accounting.workflow_wall_clock_s` measures elapsed time from the start of workflow execution through node collection and aggregate accounting. It excludes initial plan validation and the final workflow-level JSON saves, but includes per-node persistence performed during execution. It is distinct from aggregate model-call latency.

When a worker raises an exception, the workflow marks accounting as incomplete. `known_model_call_count` retains the number of collected execution records, while `model_call_count` and aggregate usage totals are set to `null` where the workflow cannot report a complete total. Inspect `accounting.complete` and `accounting.incomplete_node_ids` before treating totals as complete.

## Runtime configuration and notes

Additional settings are defined in `execution/config.py`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `LOW_CONFIDENCE_THRESHOLD` | `0.55` | Confidence below this value can trigger escalation. |
| `HIGH_CONFIDENCE_THRESHOLD` | `0.90` | Minimum trigger confidence for policy-enabled cross-checks; uses supervisor confidence after a completed pass, or candidate confidence when review is not required and supervision is skipped or not configured. |
| `SUPERVISOR_ENABLED` | `true` | Enables deterministic supervisor checks and the reviewer interface. |
| `COMBINER_MODEL` | `qwen3:4b-instruct` | Model used by the Combiner. |
| `SUPERVISOR_MODEL` | `gemma4:12b` | Independent model used by the semantic Reviewer. |
| `SUPERVISOR_MAX_TOKENS` | `512` | Maximum generated tokens for a Reviewer response. |
| `MAX_EXECUTION_ATTEMPTS` | `6` | Maximum candidate executions, including retries and cross-checks. |
| `MAX_MODEL_CALLS` | `12` | Default per-node model-call budget, subject to resolved policy overrides; not a workflow-wide limit. Reviewer calls count toward the node’s budget. |
| `MAX_EXECUTOR_WALL_CLOCK_S` | `900` | Maximum wall-clock budget for one node execution. |
| `MAX_SAME_TIER_RETRIES` | `1` | Same-tier retries for transient or malformed-output failures. |

Ollama responses are constrained to JSON schemas. Candidate responses are checked against the requested result type; Reviewer responses are checked for a valid verdict, confidence, reason, and issues list. Per-call records include model tag, tier, latency, status, and token counts when provided by Ollama. Reviewer calls use tier `reviewer` and are included in accounting. Failed model calls, reviewer errors, and workflow errors are retained in the output records to support debugging. The Reviewer is a separate call and prompt, with an independent model setting; a different model family does not make its verdict a guarantee of correctness.

For PACE GPU or memory issues, check the allocated GPU and available memory, verify that `OLLAMA_MODELS` points to persistent storage with enough quota, and consider lowering `GENERATION_NUM_CTX`. The large model has the highest GPU memory requirement. Use the repository-level PACE setup and diagnostics notebook described above.

