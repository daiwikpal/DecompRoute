# DecompRoute scripts

## End-to-end pipeline

Run from the repository root after installing the shared environment and making the configured Ollama models available:

```bash
python scripts/e2e_pipeline.py --combiner-mode dag
```

The runner performs these stages:

1. Loads `.decomproute.env` when present and checks required Ollama model tags.
2. Calls the Decomposer and validates that it returned a non-fallback plan.
3. Loads the Router, retains the original `Decision` objects, and assigns one tier per subtask.
4. Executes the DAG with the Executor, Supervisor, and semantic Reviewer.
5. Runs the Combiner either as an in-DAG synthesis node (`dag`) or as a post-workflow MCP call (`post`). `none` provides the no-Combiner baseline.
6. Reads `workflow_result["router_feedback"]`, converts conclusive correctness labels to binary rewards, skips forced and Combiner decisions, and updates the Router through its existing `update()` method.
7. Saves an updated LinUCB checkpoint separately from the trained baseline and writes a run report.

### Combiner modes

```bash
python scripts/e2e_pipeline.py --combiner-mode none --no-router-update
python scripts/e2e_pipeline.py --combiner-mode dag
python scripts/e2e_pipeline.py --combiner-mode post
```

`dag` requires at least one multi-parent `synthesis` node in the generated DAG. If the planner does not produce one, the runner stops before model execution rather than claiming the Combiner was tested. Use `post` to test the workflow-level Combiner independently of the generated DAG shape.

### Useful options

```bash
python scripts/e2e_pipeline.py --help
python scripts/e2e_pipeline.py --combiner-mode dag --max-concurrent-nodes 2
python scripts/e2e_pipeline.py --combiner-mode post --allow-partial-combiner
python scripts/e2e_pipeline.py --combiner-mode none --query "Your custom query" --expected-numbers 12 34
```

The built-in charity query checks that the final answer contains `200`, `240`, and `440`. Custom queries skip numeric assertions unless `--expected-numbers` is supplied. `--no-router-update` disables online learning. By default, eligible updates are written to a per-run checkpoint; the original trained `router/data/bandit/linucb.npz` is never overwritten.

### Outputs

Each run writes to `artifacts/e2e/<run-id>/`:

- `report.json`: combined stage results and quality checks.
- `decomposition.json`: the generated plan and planner usage.
- `routing.json`: initial tier decisions.
- `workflow_result.json`: the Executor's full workflow result.
- `router_feedback.json`: confidence/correctness feedback and reward conversion.
- `combiner_result.json`: present for post-workflow Combiner mode.
- `router_checkpoint/`: present when at least one eligible feedback update is applied.
- `executor_runs/`: detailed Executor logs.

### Offline tests

The E2E wiring tests use fake components and do not call Ollama:

```bash
python -m pytest scripts/tests/test_e2e_pipeline.py -q
```

These tests verify orchestration, mode selection, feedback filtering, and checkpoint handling. They do not validate model quality; run the live CLI to test the actual model server and MCP Combiner.
