# DecompRoute standalone base-model evaluation

This package runs the same frozen evaluation samples against standalone Ollama models, one model at a time. It is independent of the production DecompRoute Router/Executor/Combiner so the base-model measurements can later be compared with full agentic architectures.

## Included model pool

The default manifest includes the existing Qwen baselines plus the Ollama models selected under the 16 GB download-size ceiling:

- `qwen3:4b`
- `qwen3:14b`
- `gpt-oss:20b`
- `gemma4:12b`
- `deepseek-r1:14b`
- `phi4`
- `mistral-small3.2:24b`
- `mistral-nemo:12b`
- `qwen3.5:9b`
- `llama3.1:8b`

Ollama registry-reported sizes are approximate and can change when tags are updated. The `models.json` entries are the tags the runner actually pulls. Keep exact tags/digests in the run outputs. Mistral Small 3.2 24B is pinned to its Q4_K_M default tag, reported at about 15 GB; do not substitute a larger quantization if the 16 GB download ceiling is strict.

## Datasets and held-out splits

| Key | Hugging Face source | Split/config | Default samples | Scoring |
|---|---|---|---:|---|
| `gsm8k` | `openai/gsm8k` | `main` / `test` | 50 | Numeric final-answer accuracy |
| `math` | `EleutherAI/hendrycks_math` | Seven subject configs / `test` | 50 | Mathematical equivalence |
| `hotpotqa` | `hotpotqa/hotpot_qa` | `distractor` / `validation` | 50 | Answer EM and token F1 |
| `musique` | `bdsaglam/musique` | `answerable` / `validation` | 50 | Answer EM and token F1 |
| `mbpp` | `Muennighoff/mbpp` | `test` | 25 | Pass@1, if code execution enabled |
| `humaneval` | `openai/openai_humaneval` | `test` | 25 | Pass@1, if code execution enabled |
| `sst2` | `nyu-mll/glue` | `sst2` / `validation` | 50 | Classification accuracy |
| `ag_news` | `fancyzhx/ag_news` | `test` | 50 | Classification accuracy |

The runner deterministically samples records with seed 42 and saves every sample ID to `sample_manifest.json`. All models run on the same saved sample IDs. The original gold answers stay in the per-sample JSONL output. For HotpotQA and MuSiQue, the model receives question context/passages as well as the question.

## Metrics recorded for every model/sample

- Correctness and dataset-specific score (`is_correct`; QA additionally has `exact_match` and `token_f1`)
- Parse success and run completion status
- Prompt, completion and total tokens
- Request wall latency, TTFT, server prefill/decode duration and generation tokens/second
- Model loading time (separate warm-up record)
- Truncation status and error category/message
- Model tag, Ollama digest, dataset split, sample ID, prompt version, generation settings and run ID

Aggregate CSVs report accuracy, parse success, completion/failure rate, token totals/averages, P50/P95 latency, throughput and model-call count. Warm-up/load time is reported separately and excluded from per-question inference latency.

## Install dependencies

Run inside the existing `decomproute` Conda environment:

```bash
python -m pip install -r scripts/base_eval/requirements.txt
```

The repository already uses `datasets` and `math-verify`; this requirements file declares what this runner imports. Hugging Face dataset files are cached under `HF_DATASETS_CACHE` (on PACE, the Slurm script points this to persistent scratch).

## Local/PACE pilot

From the DecompRoute repository root, start Ollama and first run a small pilot:

```bash
python scripts/base_eval/run_base_eval.py --dry-run --limit 3
python scripts/base_eval/run_base_eval.py \
  --models qwen3:4b,gpt-oss:20b \
  --limit 3 \
  --out artifacts/base_eval_pilot
```

Then run the full default evaluation:

```bash
python scripts/base_eval/run_base_eval.py \
  --out "$HOME/scratch/decomproute/base_eval"
```

The runner calls `ollama pull` for each model, warms it up, runs all eight datasets sequentially, saves each sample immediately, unloads that model, and proceeds to the next model. Already-saved model/sample pairs are skipped when rerunning the same configuration. If a PACE wall-time limit stops the job, submit the same command again to resume.

Useful overrides:

```bash
# Run one model only
python scripts/base_eval/run_base_eval.py --models phi4

# Run only the math and QA benchmark subset
python scripts/base_eval/run_base_eval.py --datasets gsm8k,math,hotpotqa,musique

# Override the sample count for every selected dataset
python scripts/base_eval/run_base_eval.py --limit 10

# Use another Ollama host/port
python scripts/base_eval/run_base_eval.py --ollama-host 127.0.0.1:11435
```

## PACE Slurm job

The included Slurm file follows the PACE `ice-gpu` / `v100` pattern already present in this repository. Submit it from the repository root:

```bash
sbatch scripts/base_eval/base_eval.sbatch
```

It expects the existing `.decomproute.env` created by the repository PACE setup process. If that file does not yet exist, first run from a GPU allocation:

```bash
bash scripts/pace/setup.sh --skip-model-pulls --skip-router-embedding
```

Then submit the evaluation job. The job uses persistent scratch for Ollama weights, Hugging Face caches and results. Edit the `#SBATCH` partition/GPU/time directives if your allocation should use a different PACE resource. You can override selection/sample count without editing the script:

```bash
BASE_EVAL_MODELS='qwen3:4b,gpt-oss:20b' BASE_EVAL_LIMIT=5 \
  sbatch scripts/base_eval/base_eval.sbatch
```

To enable MBPP/HumanEval test execution, set `ENABLE_CODE_EVAL=1` when submitting:

```bash
ENABLE_CODE_EVAL=1 sbatch scripts/base_eval/base_eval.sbatch
```

**Security warning:** Code generated by an LLM is untrusted. The included Python test runner uses a separate process, temporary working directory, time limit and POSIX resource limits, but this is not a security sandbox and does not block all filesystem/network access. Do not enable code execution on a machine containing credentials or sensitive files. Prefer an approved no-network Apptainer/Singularity/container sandbox if PACE provides one.

## Output layout

Default PACE output:

```text
$HOME/scratch/decomproute/base_eval/
├── run_manifest.json
├── sample_manifest.json
├── status.json
├── models/
│   ├── qwen3_4b/
│   │   ├── run_meta.json
│   │   ├── warmup.json
│   │   ├── gsm8k.jsonl
│   │   ├── math.jsonl
│   │   ├── ...
│   │   └── summary.json
│   └── ...
├── sample_results.csv
├── model_dataset_summary.csv
├── comparison_summary.json
└── pull_logs/
```

`*.jsonl` is the authoritative per-request record. `sample_results.csv` keeps the latest outcome for each model/sample pair; `request_attempts.csv` preserves every retry. CSVs are regenerated from JSONL after every dataset/model, so they can be rebuilt if a job is interrupted. Keep the full output directory for later model/architecture comparisons. Use a separate `--out` directory when changing the selected dataset list, sample limit/seed, prompt version, generation settings or code-execution setting; the run manifest intentionally prevents mixing configurations.

## Fair-comparison controls

- Use the same `sample_manifest.json` for every model.
- Keep temperature, seed, context length, output limits and prompt version fixed.
- Keep one model loaded at a time; do not run model evaluations concurrently on the same GPU.
- Record the GPU model, Ollama version, exact model digest and quantization/tag.
- Use identical sample IDs and scoring logic when comparing against competing agentic architectures.
- Do not treat infrastructure failures as incorrect model answers; inspect `run_status` and `error_category` separately.
- For external architectures, compute total tokens and end-to-end latency across every stage, not just the final model call.
