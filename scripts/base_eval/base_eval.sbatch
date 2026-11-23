#!/usr/bin/env bash
# Sequential standalone-model benchmark on one PACE GPU.
# Submit from the DecompRoute repository root:
#   sbatch scripts/base_eval/base_eval.sbatch
# Resume by submitting the same command again; completed model/sample pairs are skipped.
#
# The partition/GPU request below follows the existing DecompRoute PACE
# decompose.sbatch configuration. Adjust only if your PACE allocation uses a
# different partition or GPU type.
#SBATCH -J dr-base-eval
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -o base-eval-%j.out

set -Eeuo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
RUNNER="$REPO_ROOT/scripts/base_eval/run_base_eval.py"
RUNTIME_ENV="$REPO_ROOT/.decomproute.env"

[[ -f "$RUNNER" ]] || { echo "Runner not found: $RUNNER" >&2; exit 2; }
mkdir -p "$REPO_ROOT/logs"

# Initialize PACE modules in non-interactive bash.
if ! type module >/dev/null 2>&1; then
    [[ -r /etc/profile ]] && source /etc/profile || true
    for module_init in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/Modules/init/bash; do
        if [[ -r "$module_init" ]]; then
            # shellcheck disable=SC1090
            source "$module_init"
            type module >/dev/null 2>&1 && break
        fi
    done
fi

if ! command -v conda >/dev/null 2>&1; then
    type module >/dev/null 2>&1 || { echo "Conda/module command unavailable." >&2; exit 2; }
    module load anaconda3
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate decomproute

if [[ -f "$RUNTIME_ENV" ]]; then
    # shellcheck disable=SC1090
    source "$RUNTIME_ENV"
else
    echo "Missing $RUNTIME_ENV." >&2
    echo "From a GPU allocation, first run:" >&2
    echo "  bash scripts/pace/setup.sh --skip-model-pulls --skip-router-embedding" >&2
    exit 2
fi

DECOMPROUTE_DATA_DIR="${DECOMPROUTE_DATA_DIR:-$HOME/scratch/decomproute}"
OLLAMA_MODELS="${OLLAMA_MODELS:-$DECOMPROUTE_DATA_DIR/ollama_models}"
HF_HOME="${HF_HOME:-$DECOMPROUTE_DATA_DIR/huggingface}"
HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$DECOMPROUTE_DATA_DIR/huggingface/datasets}"
BASE_EVAL_OUT="${BASE_EVAL_OUT:-$DECOMPROUTE_DATA_DIR/base_eval}"
OLLAMA_BIN="${OLLAMA_BIN:-$DECOMPROUTE_DATA_DIR/ollama/bin/ollama}"

[[ -x "$OLLAMA_BIN" ]] || OLLAMA_BIN="$(command -v ollama || true)"
[[ -n "$OLLAMA_BIN" && -x "$OLLAMA_BIN" ]] || { echo "Ollama binary not found. Re-run PACE setup." >&2; exit 2; }
export OLLAMA_MODELS HF_HOME HF_DATASETS_CACHE BASE_EVAL_OUT
export OLLAMA_BIN
mkdir -p "$OLLAMA_MODELS" "$HF_HOME" "$HF_DATASETS_CACHE" "$BASE_EVAL_OUT" "$DECOMPROUTE_DATA_DIR/logs"

# Use a job-local port to avoid colliding with another Ollama service on the node.
PORT="${BASE_EVAL_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"
export OLLAMA_HOST="127.0.0.1:$PORT"
export OLLAMA_KEEP_ALIVE=-1
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_NUM_PARALLEL=1

LOG_FILE="$DECOMPROUTE_DATA_DIR/logs/ollama-base-eval-${SLURM_JOB_ID}.log"
"$OLLAMA_BIN" serve >"$LOG_FILE" 2>&1 &
OLLAMA_PID=$!
cleanup() {
    kill "$OLLAMA_PID" 2>/dev/null || true
    wait "$OLLAMA_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

ready=0
for _ in $(seq 1 90); do
    if curl --silent --fail "http://$OLLAMA_HOST/api/version" >/dev/null; then
        ready=1
        break
    fi
    if ! kill -0 "$OLLAMA_PID" 2>/dev/null; then
        tail -60 "$LOG_FILE" >&2 || true
        echo "Ollama exited before becoming ready." >&2
        exit 2
    fi
    sleep 2
done
if ((ready == 0)); then
    tail -60 "$LOG_FILE" >&2 || true
    echo "Ollama did not become ready." >&2
    exit 2
fi

cd "$REPO_ROOT"
if ! python -c "import datasets, requests, math_verify" >/dev/null 2>&1; then
    echo "Installing base-evaluation Python dependencies"
    python -m pip install -r "$REPO_ROOT/scripts/base_eval/requirements.txt"
fi
echo "host=$(hostname) slurm_job=${SLURM_JOB_ID} gpu=${CUDA_VISIBLE_DEVICES:-unknown}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "ollama_host=$OLLAMA_HOST ollama_models=$OLLAMA_MODELS output=$BASE_EVAL_OUT"

ARGS=(
    --out "$BASE_EVAL_OUT"
    --ollama-host "$OLLAMA_HOST"
    --num-ctx "${BASE_EVAL_NUM_CTX:-8192}"
    --request-timeout "${BASE_EVAL_REQUEST_TIMEOUT:-900}"
)
if [[ "${ENABLE_CODE_EVAL:-0}" == "1" ]]; then
    echo "WARNING: generated Python will be executed. Ensure this job is in an approved isolated environment."
    ARGS+=(--enable-code-execution)
fi
if [[ -n "${BASE_EVAL_MODELS:-}" ]]; then
    ARGS+=(--models "$BASE_EVAL_MODELS")
fi
if [[ -n "${BASE_EVAL_DATASETS:-}" ]]; then
    ARGS+=(--datasets "$BASE_EVAL_DATASETS")
fi
if [[ -n "${BASE_EVAL_LIMIT:-}" ]]; then
    ARGS+=(--limit "$BASE_EVAL_LIMIT")
fi

python "$RUNNER" "${ARGS[@]}"
