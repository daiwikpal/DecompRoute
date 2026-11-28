#!/bin/bash
# v2 pilot: decompose ~12 pool questions with qwen2.5:14b, then swap-run them
# through the real executor backend on one GPU.
#
# Submit from router/:
#   sbatch -p ice-gpu --gres=gpu:1 -C "H100|H200|A100-80GB" -c 8 --mem=48G \
#       -t 2:00:00 scripts/pace/pilot_v2.sbatch
#
# Uses the repo .venv directly (no conda env needed) and the persistent
# Ollama install/model store under ~/scratch/ollama.
#SBATCH -J dr-pilot-v2
#SBATCH -o logs/pilot-v2-%j.out

set -euo pipefail

REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"
PY="$REPO_ROOT/.venv/bin/python"

export OLLAMA_DIR=${OLLAMA_DIR:-$HOME/scratch/ollama}
OLLAMA="$OLLAMA_DIR/bin/ollama"
export OLLAMA_MODELS=${OLLAMA_MODELS:-$OLLAMA_DIR/models}
export HF_HOME=${HF_HOME:-$HOME/scratch/huggingface}
export OLLAMA_SMALL_MODEL=${SWAP_SMALL_MODEL:-qwen3:4b-q4_K_M}
export OLLAMA_MEDIUM_MODEL=${SWAP_MEDIUM_MODEL:-qwen3:14b-q4_K_M}
export OLLAMA_LARGE_MODEL=${SWAP_LARGE_MODEL:-qwen3:32b-q4_K_M}
export DECOMP_MODEL=${DECOMP_MODEL:-qwen2.5:14b}
export OLLAMA_NUM_PARALLEL=${PILOT_OLLAMA_NUM_PARALLEL:-8}
export OLLAMA_CONTEXT_LENGTH=${PILOT_OLLAMA_CONTEXT_LENGTH:-8192}
export OLLAMA_MAX_LOADED_MODELS=4
export OLLAMA_KEEP_ALIVE=-1
export GENERATION_NUM_CTX=${GENERATION_NUM_CTX:-8192}
export GENERATION_MAX_TOKENS=${GENERATION_MAX_TOKENS:-2048}

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs "${PILOT_DIR:-data/v2/pilot}"
echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

PORT=$((20000 + RANDOM % 20000))
export OLLAMA_HOST=127.0.0.1:$PORT
export DECOMP_BASE_URL=http://127.0.0.1:$PORT/v1
OLLAMA_HOST=$OLLAMA_HOST "$OLLAMA" serve > "logs/ollama-$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until curl -sf "http://127.0.0.1:$PORT/api/version" > /dev/null; do
    kill -0 $SERVER 2>/dev/null || { echo "ollama exited"; tail -20 "logs/ollama-$SLURM_JOB_ID.log"; exit 1; }
    sleep 2
done

for m in "$DECOMP_MODEL" "$OLLAMA_SMALL_MODEL" "$OLLAMA_MEDIUM_MODEL" "$OLLAMA_LARGE_MODEL"; do
    OLLAMA_HOST=$OLLAMA_HOST "$OLLAMA" pull "$m"
    curl -sf "http://127.0.0.1:$PORT/api/generate" \
        -d "{\"model\": \"$m\", \"prompt\": \"hi\", \"stream\": false, \"think\": false}" > /dev/null
done
# supervisor model for later runs; pull now so the store has it
OLLAMA_HOST=$OLLAMA_HOST "$OLLAMA" pull "${SUPERVISOR_MODEL:-gemma4:12b}" || true
OLLAMA_HOST=$OLLAMA_HOST "$OLLAMA" ps

"$PY" -m warmstart.decompose_pool --pool data/v2/pool.jsonl \
    --out "${PILOT_DIR:-data/v2/pilot}/plans.jsonl" --limit "${PILOT_N:-12}" \
    --workers "${DECOMP_WORKERS:-$OLLAMA_NUM_PARALLEL}"

"$PY" -m warmstart.swap_runs --backend real --full-tiers small,medium \
    --plans "${PILOT_DIR:-data/v2/pilot}/plans.jsonl" \
    --out "${PILOT_DIR:-data/v2/pilot}/swaps.jsonl" --cache "${PILOT_DIR:-data/v2/pilot}/swap_cache.sqlite" \
    --workers "${SWAP_WORKERS:-8}" \
    --endpoints "large=http://127.0.0.1:$PORT,medium=http://127.0.0.1:$PORT,small=http://127.0.0.1:$PORT"

echo "pilot done"
