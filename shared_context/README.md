# Shared Context

The DecompRoute component that carries one query's state between the other
components. It is a single JSON file per query (`runs/<query_id>.json`). Each
component loads it, writes its part, and saves it. Run the commands below
from this folder.

```
pip install -r ../requirements.txt
python -m pytest
```

It holds the Decomposer's plan, the Router's tier decisions (exactly the two
inputs the Executor needs), and a summary of the Executor's result with
pointers to the Executor's own files. A Supervisor section will be added once
its output format is agreed.

## Usage

The shared context only stores and loads; it never calls a component. The
code below is the glue a pipeline script would run: it calls each component
and passes data between them through the file. The components themselves
don't import `shared_context`.

```python
from decomposer import Decomposer
from router import Router
from executor import execute_workflow
from shared_context import SharedContext

# Run the decomposer and save its plan -> runs/<query_id>.json
ctx = SharedContext.from_decomposition(Decomposer().decompose(query))

# Run the router on the saved plan and save its decisions to the same file
router = Router.load()
ctx.record_routing(router.route_plan(ctx.plan), router)

# Load the file (possibly in another process) and pass the plan and tiers
# to the executor as ordinary arguments
ctx = SharedContext.load("runs/<query_id>.json")
result = execute_workflow(ctx.plan, ctx.tiers())

# Save a summary of the executor's result, with paths to its files
ctx.record_execution(result)

ctx.clear()            # delete the file when done
```

`record_routing` also accepts `router(plan)`'s plain `{sid: tier}` dict, and
raises if the decisions don't cover exactly the plan's subtasks.

## File format

```
query_id, query, created_at
plan            the decomposer Plan as JSON, same as a line of decompositions.jsonl
                (subtasks, contracts, impact scores, terminal_id)
decomposition   planner prompt_tokens / completion_tokens / latency_s / repairs
routing         null until the router runs, then:
  lam           router cost weight
  force_large   subtask kinds pinned to large ("terminal", "first")
  decisions     {sid: {sid, tier, model, p, utility, forced}}, i.e. Decision.to_dict()
execution       null until the executor runs, then:
  run_id, status, final_answer, needs_review, stopped_at, error
  outputs       {sid: result} for every subtask that succeeded
  subtasks      {sid: {status, initial_tier, final_tier, confidence, confidence_source,
                       escalations, cross_check, needs_review, file}}
  accounting    the executor's token / latency / call-count totals
  files         absolute paths to the executor's run_dir, workflow_summary.json
                and final_answer.json (each subtask's file is under subtasks.<sid>.file)
```

`Decision.x` (the feature vector `router.update()` needs) is not stored.
Calling `route_plan` on the same plan recomputes it.

The executor's full result (every attempt and model call) is not copied in;
it is in the files `execution.files` points to. Those paths are `null` if the
executor ran with `output_dir=None`, since it then saves nothing.
