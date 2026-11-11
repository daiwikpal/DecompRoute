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
#   OLLAMA_DIR       Ollama install (bin/ollama), default ~/scratch/ollama
#   OLLAMA_MODELS    model store, default $OLLAMA_DIR/models
#   OLLAMA_{SMALL,MEDIUM,LARGE}_MODEL   tier models (see src/warmstart/executor.py)
#   OLLAMA_NUM_PARALLEL   concurrent sequences per model, default 8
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

OLLAMA_DIR=${OLLAMA_DIR:-$HOME/scratch/ollama}
export OLLAMA_MODELS=${OLLAMA_MODELS:-$OLLAMA_DIR/models}
export OLLAMA_SMALL_MODEL=${OLLAMA_SMALL_MODEL:-qwen3:4b-q4_K_M}
export OLLAMA_MEDIUM_MODEL=${OLLAMA_MEDIUM_MODEL:-qwen3:14b-q4_K_M}
export OLLAMA_LARGE_MODEL=${OLLAMA_LARGE_MODEL:-qwen3:32b-q4_K_M}
export OLLAMA_NUM_PARALLEL=${OLLAMA_NUM_PARALLEL:-8}
export OLLAMA_CONTEXT_LENGTH=${OLLAMA_CONTEXT_LENGTH:-8192}
export OLLAMA_MAX_LOADED_MODELS=3
export OLLAMA_KEEP_ALIVE=-1
OLLAMA=$OLLAMA_DIR/bin/ollama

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

../.venv/bin/python -m warmstart.swap_runs --workers "${SWAP_WORKERS:-24}" \
    --endpoints "large=$LARGE_URL,medium=$CHEAP_URL,small=$CHEAP_URL" "$@"
