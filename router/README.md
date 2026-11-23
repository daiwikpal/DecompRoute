# Router

The DecompRoute component that picks a model tier for each subtask (LinUCB
contextual bandit, warm-started from counterfactual swap runs). Run the
commands below from this folder.

## Layout

```
router/
  src/warmstart/        offline pipeline (`python -m warmstart.<module>`):
    build_pool.py       step 1: download questions with gold answers, split fit/val/test
    decompose_pool.py   step 2: run the decomposer once on every pool query
    swap_runs.py        step 3: counterfactual swap runs -> per-subtask, per-tier labels
    fit_bandit.py       step 5: tune reg on val, sweep lambda, offline evaluation
    executor.py         offline/counterfactual executor used to generate Router training labels
    scoring.py          deterministic answer scorers (mc, numeric, math, qa)
    features.py         step 4: subtask features x, labels and per-tier costs for the bandit
  src/router/           public package (`from router import Router`, `python -m router`):
    tiers.py            TIERS and MODEL_BY_TIER
    featurizer.py       Featurizer: subtask -> 67-d x (shared train/inference transform)
    linucb.py           step 5: one ridge per tier (warm start + online updates)
    routing.py          step 6: Router + Decision -> per-subtask tier decisions
    __main__.py         routing-only CLI
  scripts/pace/
    decompose.sbatch    Slurm job: Ollama on one GPU + decompose_pool
    swap_runs.sbatch    Slurm job: Ollama serving the three tiers + swap_runs
tests/                  pytest suite (no network needed)
data/                   generated; pool.jsonl, splits.json, plans.jsonl, swaps.jsonl, features/, bandit/ (+ .meta.json) are committed
logs/                   Slurm and Ollama logs, git-ignored
```

## Setup

Use the shared Conda environment from the repository root (see the top-level
README). The root requirements install both Router and Decomposer in editable
mode. Activate the environment and install from the repository root, then
work from `router/` so generated data paths remain relative to this component:

```
# from the repository root
conda activate decomproute
python -m pip install -r requirements.txt
# After the PACE setup has generated it, load shared runtime/cache settings.
if [ -f .decomproute.env ]; then source .decomproute.env; fi
cd router
python -m pytest -q
```

The commands below assume the shared environment is installed; the PACE
Slurm scripts activate it automatically from `.decomproute.env`. For local
commands, activate `decomproute` and run them from `router/`.

## Step 1: build the query pool

```
python -m warmstart.build_pool            # 2,000 queries -> data/
python -m warmstart.build_pool --counts mmlu_pro=20,math=10,gsm8k=10,hotpotqa=10 --out-dir data/smoke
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

## Step 2: decompose the pool

Runs `decomposer.Decomposer` (same planner, prompt and settings as at runtime)
once per pool query and writes `data/plans.jsonl`, one line per query:

```json
{"qid": "gsm8k-00035", "source": "gsm8k", "split": "fit", "task_format": "open",
 "scorer": "numeric", "answer": "36", "n_subtasks": 3, "is_fallback": false,
 "repairs": [], "prompt_tokens": 1215, "completion_tokens": 310, "latency_s": 4.2,
 "plan": {"query": "...", "subtasks": [...], "terminal_id": "s3", "is_fallback": false},
 "calls": [{"attempt": 1, "model": "qwen2.5:3b", "raw_output": "...", "error": null, ...}]}
```

`data/plans.jsonl.meta.json` records the planner settings, a hash of the
planner prompt, the pool hash and the git commit. The run is resumable: done
qids are skipped, and resuming with different planner settings is refused.
Queries whose planner calls all failed at the transport level are not written,
so a rerun retries them. Plans the decomposer couldn't repair are written as
its single-node fallback (`is_fallback: true`).

On PACE, run the repository-level setup first from an allocated GPU node:
`bash scripts/pace/setup.sh` (see the root README). This installs the shared
Conda environment, the pinned user-space Ollama binary, and the configured
model/cache directories under `~/scratch/decomproute`. The Slurm scripts below
reuse that setup and the generated `.decomproute.env`; submit them from
`router/`:

```
mkdir -p logs
sbatch -p coc-gpu -t 1:00:00 scripts/pace/decompose.sbatch --limit 50 --out data/pilot/plans.jsonl
sbatch -p coc-gpu -t 1:00:00 scripts/pace/decompose.sbatch      # all 2,000 -> data/plans.jsonl
```

Elsewhere, start any OpenAI-compatible server (e.g. `ollama serve` with
`OLLAMA_CONTEXT_LENGTH=8192`, since HotpotQA prompts reach ~2.9k tokens) and
run `python -m warmstart.decompose_pool`. Use `DECOMP_BASE_URL`
and `DECOMP_MODEL` (or `--base-url` / `--model`) to point it elsewhere.

With `qwen2.5:3b` on one V100 and 8 concurrent requests, throughput is about
1 query/s, so all 2,000 take about 35 minutes.

## Step 3: swap runs (subtask labels)

For each plan, `warmstart.swap_runs`:

1. Runs every subtask on the reference tier (large) and scores the terminal
   answer: `q_ref`.
2. For each cheaper tier and each subtask, runs that subtask on the cheaper
   tier with its parents' reference results, re-runs its descendants on large,
   reuses the reference results everywhere else, and scores again.
3. Runs the whole question directly on every tier (query-level baseline).

`labels[subtask][tier]` is 1 if the final answer is still correct with that
subtask on that tier (`labels[*][large] = q_ref`). Output: `data/swaps.jsonl`
(one JSON line per query; schema in the module docstring) and
`data/swaps.jsonl.meta.json` (models and digests, settings, input hash).

| Tier | Model (`MODEL_BY_TIER`, env override) |
|---|---|
| small | `qwen3:4b-q4_K_M` (`OLLAMA_SMALL_MODEL`) |
| medium | `qwen3:14b-q4_K_M` (`OLLAMA_MEDIUM_MODEL`) |
| large | `qwen3:32b-q4_K_M` (`OLLAMA_LARGE_MODEL`) |

The `src/warmstart/executor.py` module is a simplified counterfactual runner
used to generate Router training labels. It is separate from the integrated
runtime DAG Executor in the repository-level `executor/` component:

- **Subtask inputs:** a subtask sees its description, with `{output_name}`
  references filled in, plus its parents' results. The terminal node also sees
  the original question and an answer-format hint, so its answer can be scored.
- **Answer format:** every response ends with `ANSWER: <answer>`. Only that
  extracted answer is passed downstream and scored.
- **Generation settings:** Qwen3 thinking is off, temperature 0, seed 0, and at
  most 1,024 output tokens.
- **Cache:** all responses are cached in `data/swap_cache.sqlite`, so reruns
  and repeated prompts are free.

Scorers (`src/warmstart/scoring.py`):

- `mc`: option letter.
- `numeric`: last number.
- `math`: math-verify.
- `qa`: SQuAD-normalized match, or the gold tokens inside the prediction.

Every gold answer in the pool scores as correct against itself.

```
mkdir -p logs
sbatch -t 1:00:00 scripts/pace/swap_runs.sbatch --limit 20 --out data/pilot/swaps.jsonl
sbatch -t 8:00:00 scripts/pace/swap_runs.sbatch          # all 2,000; resubmit to resume
```

Or split into 5 disjoint shards, one 80 GB GPU each, then merge:

```
for i in 0 1 2 3 4; do
  sbatch -J dr-swaps-$i -p ice-gpu --gres=gpu:1 -C "H100|H200" -c 12 -t 2:00:00 scripts/pace/swap_runs.sbatch \
    --shard $i/5 --out data/swaps/shard$i.jsonl --cache data/swaps/shard$i.sqlite
done
python -m warmstart.swap_runs --merge data/swaps/shard*.jsonl --out data/swaps.jsonl
```

Shards are assigned by a hash of the qid, so a resubmitted shard resumes the same
queries. Each shard has its own cache, because several jobs writing one SQLite
file on Lustre isn't safe.

The job wants 2 GPUs with ~48 GB each: large on one, small and medium on the
other. With one 80 GB GPU (`--gres=gpu:a100:1 -C A100-80GB`) all three tiers
share it. The 2,000 plans need about 36k calls, 21k of them on large. These
model/context/concurrency defaults are specific to the offline training job;
`SWAP_SMALL_MODEL`, `SWAP_MEDIUM_MODEL`, `SWAP_LARGE_MODEL`,
`SWAP_OLLAMA_CONTEXT_LENGTH`, and `SWAP_OLLAMA_NUM_PARALLEL` override them.
The 32B tier is not intended for the 16 GB V100 used by the integrated runtime.

## Step 4: features (router input x)

```
HF_HOME="${HF_HOME:-$HOME/scratch/decomproute/huggingface}" python -m warmstart.features
# options: --swaps --plans --out data/features --model BAAI/bge-small-en-v1.5 --pca-dim 64 --batch-size 64 --device cpu
```

One row per (qid, subtask) in plans.jsonl order. Each row's `x` is 67 features:
64 PCA components of a `BAAI/bge-small-en-v1.5` embedding of
`f"Task: {description}\nQuestion: {query}"` (Task first — bge truncates at 512
tokens and the queries are long), plus `reach`, `is_bottleneck`, `is_terminal`.
PCA and the standardizer are fit on the fit split only.

Outputs in `data/features/`:

- `features.npz`: `X` (float32 Nx67), `Y` (int8 Nx3, labels per tier in
  `TIERS` order), `C` (float32 Nx3, `params_B * tokens` per tier, normalized so
  the mean large cost on the fit split is 1.0), raw `prompt_tokens` /
  `completion_tokens` per tier, and the `qid`/`sid`/`split`/`source` arrays.
- `featurizer.npz`: fitted PCA + scaler + embed model name/revision;
  `Featurizer.load(path).transform(query, subtasks)` reproduces the exact
  training-time transform for inference.
- `features.meta.json`: feature names, params_B, cost normalizer, PCA
  explained variance, split counts, input sha256s, git commit.

## Step 5: fit the bandit (LinUCB warm start)

```
python -m warmstart.fit_bandit
# options: --features data/features/features.npz --plans data/plans.jsonl --out data/bandit --seed 0
```

`router.linucb.LinUCB` keeps one ridge regression per tier over
`x_aug = [x, 1.0]`; `fit` warm-starts every arm on the full-information swap
labels (closed form), `update` is the online Sherman-Morrison step used at
deployment. The decision rule is `argmax_k ucb_k(x) - lam * cost_k` where
`cost_k` is the tier's *expected* cost (fit-split mean of C) — realized
tokens are unknown at decision time.

`fit_bandit` tunes `reg` on val Brier (ablations: prior / meta / embed /
full), sweeps `lam`, and selects three operating points on val only:
`max_acc`, `match_large` (cheapest within 0.01 of always-large), and
`half_cost`. NOTE: reported "accuracy" is a per-subtask single-swap estimate
(the label assumes all other subtasks on large), not end-to-end accuracy.

Outputs in `data/bandit/`:

- `linucb.npz`: the full model, tuned reg, fit on the fit split only.
- `curve.csv`: `model, split, lam, accuracy, cost, frac_small/medium/large`.
- `results.json`: reg tables, per-arm Brier/AUC, operating points, baselines
  (always-tier, random, cost-matched random, oracle), the forced-large
  variant (terminal + first subtasks pinned to large), input hash, commit.

## Step 6: router component (callable per-subtask picker)

`router.Router` wraps the trained `LinUCB` + `Featurizer` into a
per-subtask model picker. It only *decides* — the integrated runtime Executor
runs the models. The example below uses `warmstart.executor.execute_plan` for
offline counterfactual label generation:

```python
router = Router.load()                        # data/bandit + data/features, lam from results.json
decisions = router.route_plan(plan)           # {sid: Decision(tier, model, p, utility, forced, x)}
tier = router.route_subtask(query, subtask).tier  # lone subtask (needs reach/is_bottleneck/is_terminal on it)
assign = router(plan)                         # {sid: tier} -> the executor's assign argument
results = execute_plan(plan_dict, chat, assign, scorer)

# online feedback: the integrated pipeline converts eligible, conclusive
# Supervisor reviews of the original Router-assigned tier to binary rewards.
# Forced decisions and Combiner synthesis nodes are excluded.
router.update(decisions, rewards)             # rewards = {sid: 0.0|1.0}
router.save("data/bandit/linucb.npz")
```

`plan` may be a decomposer `Plan`, a plain `{query, subtasks, terminal_id}`
dict, or a plans.jsonl row. `Router.load(..., force_large={"terminal","first"})`
pins terminal and/or no-dependency subtasks to large; `alpha=` enables UCB
exploration for online use.

Routing-only CLI:

```
HF_HOME="${HF_HOME:-$HOME/scratch/decomproute/huggingface}" python -m router --qid gsm8k-01380 [--force terminal,first] [--lam 0.15] [--json]
```
