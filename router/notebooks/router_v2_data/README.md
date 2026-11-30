# Router V2 notebook data

`summary.csv` contains overall and per-dataset results. `per_question.csv`
backs the tables, cost breakdown and online trends. `paired.csv` contains
matched-question comparisons after all three live runs finish.
`metadata.json` records the split, configuration, and completion status.
`feature_ablation.csv` captures the offline base-vs-all-node comparison from
the saved V2 training outputs.

Regenerate from the repository root after the live jobs finish:

```bash
.venv/bin/python -m warmstart.v2_report --data router/data/v2 \
  --out router/notebooks/router_v2_data
```

Use `--ablations-only` to generate only the six fixed-tier rows before the live
runs finish. The source inputs are `router/data/v2/plans.jsonl`,
`router/data/v2/swaps.jsonl`, and `router/data/v2/eval/{frozen_v1,frozen_v2,adaptive_v2}.jsonl`.
The live JSONL files retain raw decisions, feedback, and model-call records.

PACE jobs for this run: `7367604` (V2 frozen), `7367648` (V1 frozen),
`7367649` (V2 adaptive), `7367666` (report). All three policy jobs use
H200s, the same plan file and seed, `--alpha 0 --escalation off --combiner`,
and their own result file. V2 adaptive starts from `bandit_allnode`, not
from a previously updated checkpoint.
