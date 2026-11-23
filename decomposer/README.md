# Decomposer

The DecompRoute component that turns a query into a subtask DAG. Run the
commands below from this folder.

## Layout

```
decomposer/
  schema.py    Subtask / Plan data model (I/O contracts, impact fields)
  dag.py       validation, repair, dependency-impact scoring, single-node fallback
  prompts.py   planner prompt + few-shot examples
  planner.py   Decomposer: query -> Plan, logs tokens and latency per call
notebooks/01_decomposer.ipynb   hand-written DAGs + live planner runs
tests/                          pytest suite (no LLM needed)
outputs/
  decompositions.jsonl          final Plans for the notebook's 6 sample queries (qwen2.5:3b)
  planner_calls.jsonl           raw planner output for the same runs, before cleanup and repair
```

## Setup

```
pip install -r requirements.txt
ollama pull qwen2.5:14b
python -m pytest
jupyter lab notebooks/01_decomposer.ipynb
```

The planner talks to any OpenAI-compatible endpoint. Ollama is the default
(`http://localhost:11434/v1`). To use a vLLM server on PACE instead, set
`DECOMP_BASE_URL` and `DECOMP_MODEL`, or pass a `DecomposerConfig`.

## Plan format

Each subtask has `id`, `description`, `task_type`, `output_name`, `output_type`,
`depends_on` and `complexity` (1-5), all emitted by the planner. Descriptions
refer to parent outputs as `{output_name}`. The executor sees only the
description plus its parents' outputs, never the original query.

Computed from the graph, not by the LLM:

- `inputs`: input contract, i.e. the name and type of each parent's output.
- `reach`: (descendants + 1) / plan size.
- `is_bottleneck`: every source-to-terminal path passes through this node.
  This is the directed-graph version of an articulation point, computed with
  dominators.
- `dependency_impact`: 0.7 * reach + 0.3 * is_bottleneck. Bucketed into
  `low` / `high` / `very_high`. Weights and thresholds
  are set in `ImpactConfig`.

Every plan has exactly one terminal node. If the planner returns several sinks,
a synthesis node is added to join them. A single-node plan uses the original
query verbatim; that is the query-level baseline case. If the planner output
can't be repaired after retries, the Decomposer falls back to a single node.
