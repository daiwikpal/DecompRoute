# DecompRoute Combiner MCP

The Combiner is an MCP server that synthesizes available subtask outputs
using a local Ollama model and returns an answer, a guarded heuristic
combination-confidence score, and source metadata. Its workflow adapter
explicitly accounts for partial, failed, and unexecuted tasks.

The Combiner supports post-execution synthesis of an Executor workflow.
The Executor also provides an optional integration that routes eligible
multi-parent synthesis nodes through its combiner adapter during workflow
execution. These are separate integration modes; enabling one does not
automatically invoke the other.

## Responsibilities

- `server.py`: exposes `combine_subtask_outputs` and `combine_executor_workflow`
  through MCP. The four specialized tools are still available independently.
- `integrations/executor_adapter.py`: converts the actual Decomposer `Plan` and
  Executor `workflow_result` structures into the Combiner input contract.
- `client.py`: starts the Combiner MCP server over stdio and calls its workflow
  integration tool. It can be imported by an orchestration process.
- `processor.py`: packages the subtask outputs and orchestrates synthesis.
- `synthesis.py`: calls Qwen (or another Ollama model) and returns answer,
  combination confidence, and a concise reason.
- `schemas.py`: Pydantic input/output contracts.
- `tools/`: optional standalone arithmetic, QA evidence, code-test, and
  classification helpers. The main synthesis pipeline does not automatically
  run these validators; it combines the outputs supplied by Executor.

## Installation

The Combiner is part of the shared DecompRoute Python environment.

### 1. Activate the shared environment

From the repository root:

```bash
conda activate decomproute
```

### 2. Install project dependencies

```bash
python -m pip install -r requirements.txt
```

The root `requirements.txt` installs the Combiner and its dependencies alongside the other DecompRoute components.

### 3. Verify installation

```bash
python -m pip check
```

The Combiner does not require a separate Conda environment or virtual environment when used within DecompRoute.

Its `pyproject.toml` retains the package metadata, build configuration and dependency declarations.

For standalone development outside the integrated repository, the Combiner can still be installed independently.

## Post-execution workflow synthesis

The Router does not own subtask outputs; it produces model-tier decisions. The
Executor runs the DAG and returns `workflow_result` with `node_results`,
`execution_order`, `outputs`, `terminal_id`, `status`, and accounting metadata.
After `execute_workflow` returns, the orchestration caller can invoke the
Combiner MCP client:

```python
from combiner.client import call_combiner_executor_workflow

# `decomposition` is the same Plan/dict passed to execute_workflow.
# `workflow_result` is the dict returned by execute_workflow.
combined = await call_combiner_executor_workflow(
    decomposition,
    workflow_result,
)

# Incomplete workflows rejected by the default gate return a structured
# response. The orchestration layer should handle that state explicitly.
if combined.get("status") == "rejected":
    raise RuntimeError(combined.get("error", "Combiner rejected the workflow."))

# Keep the Executor result intact; attach the Combiner result separately.
workflow_result["combined_result"] = combined

print(combined["answer"])
print(combined["combination_confidence"])
print(combined["confidence_reason"])
```

This client call runs after Executor completion. It does not replace the
Executor's terminal node or modify the completed execution graph. Router
decisions are already reflected in the Executor's starting tiers and
per-node execution metadata, so the Combiner does not need a direct
Router call.

This mode is separate from the optional in-workflow combiner route
described below. Calling this helper after a workflow that already used
the combiner route requests an additional synthesis operation.

If a caller already has normalized results instead of an Executor
workflow, it can use `call_combiner_subtask_outputs(question, outputs)`
from the same client module.

The helper uses MCP stdio transport and launches `python -m combiner.server`
with the current Python interpreter. Therefore the environment running the
caller must have the editable Combiner package installed as shown above.

## Optional Executor synthesis-node integration

The Executor supports an experimental in-workflow combiner route through
its `enable_combiner` option. This is disabled by default.

When enabled, nodes with `task_type="synthesis"` and more than one declared
dependency are routed through the Executor's `execute_combiner_node()`
integration. Other nodes continue through the ordinary executor.

From the repository root:

```python
from executor import execute_workflow

workflow_result = execute_workflow(
    decomposition,
    initial_tiers,
    output_dir="executor/execution_outputs/workflows",
    enable_combiner=True,
    stop_on_review=False,
    max_concurrent_nodes=2,
)
```

The Executor-side adapter receives resolved node inputs, direct-parent
outputs, parent execution results, and the original query. This route
executes within the workflow rather than waiting for the entire workflow
to finish.

Eligibility depends on the saved plan. Enabling the option does not
guarantee a Combiner invocation: a plan without a multi-parent synthesis
node continues without using this route.

`max_concurrent_nodes` controls Executor scheduling, not Combiner
configuration. Eligible synthesis nodes still wait for all declared
dependencies to succeed.

The repository-level `Orchestration.ipynb` demonstrates plan generation,
routing, SharedContext persistence, and execution with these options.
See the Executor README for scheduling behavior, concurrency
restrictions, and execution records.

## Relationship to Executor review

The Executor's semantic Reviewer uses the independent `SUPERVISOR_MODEL`
setting (default `gemma4:12b`); Combiner synthesis uses `COMBINER_MODEL`
(default `qwen3:4b-instruct`). They are separate model calls with separate
responsibilities. Disabling the optional Combiner route does not disable
Executor review, and enabling that route does not by itself enable or
disable review.

## Native MCP tool option

If another MCP host manages the server process itself, call
`combine_executor_workflow` with two arguments:

- `decomposition`: the Decomposer Plan (dict or serialized Pydantic model)
- `workflow_result`: the full dict returned by `execute_workflow`

Set `allow_partial=true` only when you deliberately want to synthesize an
incomplete/failed workflow's completed portion. By default, only workflows
with status `succeeded` are accepted.

For already-normalized inputs, call `combine_subtask_outputs` with
`user_question`, `subtask_outputs`, and optional `workflow_metadata`.

The workflow-status mapping, missing-task accounting, rejection gate,
and incomplete-workflow confidence ceilings below describe the
post-execution workflow adapter. Do not assume that every field or gate
applies unchanged to the Executor's synthesis-node integration.

## Important semantics

- The adapter preserves native task types (`lookup`, `extraction`, `arithmetic`,
  `reasoning`, `code`, `classification`, `synthesis`) instead of forcing them
  into the Combiner's earlier narrower vocabulary.
- Executor's `succeeded` status maps to Combiner `success`; `failed` maps to
  `failed`. Planned tasks omitted from `node_results` are explicitly represented
  with status `not_executed` and a null output. This is accounting metadata, not
  a fabricated Executor result. Skipped, pending, blocked, and cancelled node
  statuses also map to `not_executed`.
- The adapter records `expected_task_ids`, `returned_task_ids`,
  `unexecuted_task_ids`, `failed_task_ids`, and `partial_task_ids` in
  `workflow_metadata`. `combined_node_count` counts returned nodes with an
  executed status (`success`, `partial`, or `failed`); `normalized_task_count`
  includes explicit not-executed placeholders.
- The final response includes `unexecuted_task_ids`, `failed_task_ids`, and
  `partial_task_ids`, and `unidentified_unexecuted_count`. `source_task_ids`
  contains only tasks for which the Executor returned a node result; unexecuted
  tasks are not listed as sources. If normalized metadata supplies only an
  expected task count and not the missing IDs, the count discrepancy is still
  recorded without inventing task IDs.
- Pending task IDs supplied through normalized `workflow_metadata` (for example,
  `pending_subtasks`) are also carried into the structured unresolved-issue and
  unexecuted-task fields.
- Incomplete task states impose deterministic confidence ceilings after the
  model's synthesis estimate: partial-only workflows are capped below 0.85;
  any failed or unexecuted task caps the score at 0.64 or lower as the number of
  such tasks increases. These are conservative heuristic ceilings, not
  calibrated probabilities.
- An incomplete workflow rejected because `allow_partial=false` returns a
  structured object with `status: "rejected"`, `error_code:
  "incomplete_workflow"`, and `allow_partial_required: true`, rather than
  surfacing an unhandled tool exception. A workflow with no executed results
  returns `error_code: "no_usable_subtask_outputs"`.
- Executor confidence and tier/escalation/cross-check metadata are preserved as
  provenance. They are not treated as evidence that the answer is correct.
- The Executor currently does not emit a general evidence list, so the adapter
  does not invent one.
- `combination_confidence` begins as a model-generated heuristic for
  consistency and completeness, then receives a deterministic upper-bound check
  for known partial, failed, and unexecuted tasks. It is not a calibrated
  probability of factual correctness.
- In post-execution mode, the Combiner adds synthesis after the Executor
  has returned its terminal output. In the optional in-workflow mode,
  eligible synthesis nodes use the Executor's combiner adapter.
  Neither mode automatically enables the other.

## Tests

After installing the package as described above, install pytest and run
the suite from `combiner-mcp/`:

```bash
python -m pip install pytest
python -m pytest -q
```