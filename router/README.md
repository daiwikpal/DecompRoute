# Router

The DecompRoute component that picks a model tier for each subtask (LinUCB
contextual bandit, warm-started from counterfactual swap runs). Run the
commands below from this folder.

## Layout

```
router/
  warmstart/
    build_pool.py   step 1: download questions with gold answers, split fit/val/test
tests/              pytest suite (no network needed)
data/               generated, git-ignored (pool.jsonl, splits.json)
```

## Setup

Use the shared venv at the repo root (see the top-level README), then:

```
../.venv/bin/python -m pytest
```

## Step 1: build the query pool

```
../.venv/bin/python -m warmstart.build_pool            # 2,000 queries -> data/
../.venv/bin/python -m warmstart.build_pool --counts mmlu_pro=20,math=10,gsm8k=10,hotpotqa=10 --out-dir data/smoke
```

The first full run downloads about 340 MB from the Hugging Face Hub (mostly
HotpotQA). Setting `HF_TOKEN` gives higher rate limits. The output is
deterministic for a given `--seed`: each dataset is pinned to its current Hub
commit, and the commit is recorded in `splits.json`.

| Source | HF dataset | Split drawn from | N | `scorer` | Gold `answer` |
|---|---|---|---|---|---|
| MMLU-Pro | `TIGER-Lab/MMLU-Pro` | test (no train split exists) | 800 | `mc` | option letter A-J |
| MATH | `EleutherAI/hendrycks_math` (7 subjects) | train (MATH-500 comes from test) | 400 | `math` | last `\boxed{}` of the solution |
| GSM8K | `openai/gsm8k` `main` | train | 400 | `numeric` | number after `####`, commas removed |
| HotpotQA | `hotpotqa/hotpot_qa` `distractor` | train | 400 | `qa` | answer string |

Each source is split 70/15/15 into fit/val/test on its own, so every split has
the same source mix (1,400 / 300 / 300 overall). Splits are by query.

`data/pool.jsonl`, one line per query:

```json
{"qid": "gsm8k-00035", "source": "gsm8k", "task_format": "open", "scorer": "numeric",
 "query": "Mr. Sanchez found out that ...", "answer": "36", "split": "fit", "meta": {"row": 35}}
```

- `query` is the text handed to the decomposer. MMLU-Pro uses HybridFlow's layout
  (question, blank line, `A. ...` per option).
- HotpotQA `query` is the question followed by its 10 context paragraphs. If
  the context is over ~1,100 words (~1,500 tokens), distractor paragraphs are
  dropped from the end. Supporting paragraphs are always kept.
- `meta` holds per-source fields (MMLU-Pro category and option text, MATH
  subject and level, HotpotQA type and level).

`data/splits.json` holds the seed, the counts, dataset revisions, the qids
per split, and `mmlu_pro_pool_question_ids`. Exclude those ids from any
MMLU-Pro evaluation run.
