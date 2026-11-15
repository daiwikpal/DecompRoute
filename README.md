# DecompRoute
DecompRoute: Evaluating Decomposition-Aware LLM Routing Under Cost and Latency Constraints

## Components

- `decomposer/`: query -> subtask DAG
- `router/`: per-subtask model-tier routing
- `executor/`: subtask execution with escalation, fallback, and cross-checking
- `shared_context/`: per-query JSON file that carries the plan, routing decisions and execution summary between components

## Setup

One shared venv at the repo root covers every component:

```
uv venv --python 3.12 .venv      # or: python3.12 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Each component also keeps its own `requirements.txt`, so it can be installed
on its own (e.g. on PACE).
