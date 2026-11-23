#!/bin/bash
# Serve the three Qwen3 tiers with Ollama and run the swap runs.
#
# Submit from router/ (arguments go to warmstart.swap_runs):
#   sbatch -t 1:00:00 scripts/pace/swap_runs.sbatch --limit 20 --out data/pilot/swaps.jsonl
#   sbatch -t 8:00:00 scripts/pace/swap_runs.sbatch
# The run resumes (and every response is cached), so resubmit the same command
# if the job hits its time limit.
#
# With 2 GPUs, large gets GPU 0 and small + medium share GPU 1 (40-48 GB each is
# enough at 8 parallel sequences x 8k context). With 1 GPU, all three tiers
# share it, which needs ~70 GB (A100-80GB / H100 / H200).
#
# Environment overrides:
#   OLLAMA_DIR       Ollama install directory, default $DECOMPROUTE_DATA_DIR/ollama
#   OLLAMA_MODELS    model store, default $OLLAMA_DIR/models
#   OLLAMA_{SMALL,MEDIUM,LARGE}_MODEL   tier models (see src/warmstart/executor.py)
#   SWAP_OLLAMA_NUM_PARALLEL   concurrent sequences per model, default 8
#   SWAP_OLLAMA_CONTEXT_LENGTH context length, default 8192
#   SWAP_{SMALL,MEDIUM,LARGE}_MODEL model tags for this experiment
#   SWAP_WORKERS     queries in flight, default 24
#SBATCH -J dr-swaps
#SBATCH -p coc-gpu
#SBATCH --gres=gpu:2
#SBATCH -C "L40S|A40|A100-80GB|A100-40GB"
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 1:00:00
#SBATCH -o logs/swaps-%j.out

set -euo pipefail

# Resolve and activate the repository-level environment installed by setup.sh.
if [[ -z "${SLURM_SUBMIT_DIR:-}" ]]; then
    echo "Submit this script with sbatch from the router/ directory." >&2
    exit 2
fi
REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"
RUNTIME_ENV="$REPO_ROOT/.decomproute.env"
if [[ ! -f "$RUNTIME_ENV" ]]; then
    echo "Missing $RUNTIME_ENV. Run bash scripts/pace/setup.sh from a GPU allocation first." >&2
    exit 2
fi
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
    if type module >/dev/null 2>&1; then
        module load anaconda3
    else
        echo "Conda is unavailable in this Slurm job; load the anaconda3 module." >&2
        exit 2
    fi
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate decomproute
# Restore the Ollama runtime, cache locations, and installed component paths.
# shellcheck disable=SC1090
source "$RUNTIME_ENV"
PYTHONPATH="$REPO_ROOT/decomposer:$REPO_ROOT/router/src:$REPO_ROOT/executor:$REPO_ROOT/combiner-mcp/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH

DECOMPROUTE_DATA_DIR=${DECOMPROUTE_DATA_DIR:-$HOME/scratch/decomproute}
OLLAMA_DIR=${OLLAMA_DIR:-$DECOMPROUTE_DATA_DIR/ollama}
OLLAMA_BIN=${OLLAMA_BIN:-$OLLAMA_DIR/bin/ollama}
[[ -x "$OLLAMA_BIN" ]] || { echo "Ollama binary not found: $OLLAMA_BIN" >&2; exit 2; }
OLLAMA="$OLLAMA_BIN"
export OLLAMA_MODELS=${OLLAMA_MODELS:-$DECOMPROUTE_DATA_DIR/ollama_models}
export OLLAMA_SMALL_MODEL=${SWAP_SMALL_MODEL:-qwen3:4b-q4_K_M}
export OLLAMA_MEDIUM_MODEL=${SWAP_MEDIUM_MODEL:-qwen3:14b-q4_K_M}
export OLLAMA_LARGE_MODEL=${SWAP_LARGE_MODEL:-qwen3:32b-q4_K_M}
export OLLAMA_NUM_PARALLEL=${SWAP_OLLAMA_NUM_PARALLEL:-8}
export OLLAMA_CONTEXT_LENGTH=${SWAP_OLLAMA_CONTEXT_LENGTH:-8192}
export OLLAMA_MAX_LOADED_MODELS=3
export OLLAMA_KEEP_ALIVE=-1

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader)

PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null || true' EXIT

# start_server <gpu list> <name>; prints the server URL
start_server() {
    local port=$((20000 + RANDOM % 20000))
    CUDA_VISIBLE_DEVICES=$1 OLLAMA_HOST=127.0.0.1:$port \
        "$OLLAMA" serve > "logs/ollama-$SLURM_JOB_ID-$2.log" 2>&1 &
    PIDS+=($!)
    until curl -sf "http://127.0.0.1:$port/api/version" > /dev/null; do
        kill -0 "${PIDS[-1]}" 2>/dev/null || { echo "ollama ($2) exited" >&2; tail -20 "logs/ollama-$SLURM_JOB_ID-$2.log" >&2; exit 1; }
        sleep 2
    done
    echo "http://127.0.0.1:$port"
}

# warm <url> <model>: pull if missing and load it before timing starts
warm() {
    OLLAMA_HOST=${1#http://} "$OLLAMA" pull "$2" > /dev/null
    curl -sf "$1/api/generate" -d "{\"model\": \"$2\", \"prompt\": \"hi\", \"stream\": false, \"think\": false}" > /dev/null
}

if (( ${#GPUS[@]} >= 2 )); then
    LARGE_URL=$(start_server "${GPUS[0]}" large)
    CHEAP_URL=$(start_server "${GPUS[1]}" cheap)
else
    LARGE_URL=$(start_server "${GPUS[0]}" all)
    CHEAP_URL=$LARGE_URL
fi
warm "$LARGE_URL" "$OLLAMA_LARGE_MODEL"
warm "$CHEAP_URL" "$OLLAMA_MEDIUM_MODEL"
warm "$CHEAP_URL" "$OLLAMA_SMALL_MODEL"
OLLAMA_HOST=${LARGE_URL#http://} "$OLLAMA" ps
OLLAMA_HOST=${CHEAP_URL#http://} "$OLLAMA" ps

python -m warmstart.swap_runs --workers "${SWAP_WORKERS:-24}" \
    --endpoints "large=$LARGE_URL,medium=$CHEAP_URL,small=$CHEAP_URL" "$@"
