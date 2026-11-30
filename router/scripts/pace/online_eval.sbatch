#!/bin/bash
# Frozen/adaptive online eval: 3 Qwen3 tiers + qwen2.5:14b planner-free
# execution + gemma4:12b supervisor reviewer. ~78 GB loaded -> H200 preferred.
#
# Submit from router/ (arguments go to warmstart.online_eval):
#   sbatch -p ice-gpu --gres=gpu:1 -C "H200|H100" -c 8 --mem=64G -t 8:00:00 \
#       scripts/pace/online_eval.sbatch --mode frozen --out data/eval/frozen.jsonl
#   sbatch -p ice-gpu --gres=gpu:1 -C "H200|H100" -c 8 --mem=64G -t 8:00:00 \
#       scripts/pace/online_eval.sbatch --mode adaptive --alpha 0.3 \
#           --out data/eval/adaptive.jsonl --checkpoint-dir data/eval/adaptive_router
# Resumable; resubmit the same command if it hits the time limit.
#SBATCH -J dr-online-eval
#SBATCH -o logs/online-eval-%j.out

set -euo pipefail

REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"
PY="$REPO_ROOT/.venv/bin/python"
export PYTHONPATH="$REPO_ROOT/decomposer:$REPO_ROOT/router/src:$REPO_ROOT/executor:$REPO_ROOT/combiner-mcp/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

export OLLAMA_DIR=${OLLAMA_DIR:-$HOME/scratch/ollama}
OLLAMA="$OLLAMA_DIR/bin/ollama"
export OLLAMA_MODELS=${OLLAMA_MODELS:-$OLLAMA_DIR/models}
export HF_HOME=${HF_HOME:-$HOME/scratch/huggingface}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export OLLAMA_SMALL_MODEL=${OLLAMA_SMALL_MODEL:-qwen3:4b-q4_K_M}
export OLLAMA_MEDIUM_MODEL=${OLLAMA_MEDIUM_MODEL:-qwen3:14b-q4_K_M}
export OLLAMA_LARGE_MODEL=${OLLAMA_LARGE_MODEL:-qwen3:32b-q4_K_M}
export SUPERVISOR_MODEL=${SUPERVISOR_MODEL:-gemma4:12b}
export COMBINER_MODEL=${COMBINER_MODEL:-qwen3:4b-instruct}
export OLLAMA_NUM_PARALLEL=${EVAL_OLLAMA_NUM_PARALLEL:-4}
export OLLAMA_CONTEXT_LENGTH=${EVAL_OLLAMA_CONTEXT_LENGTH:-8192}
export OLLAMA_MAX_LOADED_MODELS=4
export OLLAMA_KEEP_ALIVE=-1
export GENERATION_NUM_CTX=8192
export GENERATION_MAX_TOKENS=2048

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"$PY" -c 'from execution.workflow_executor import execute_workflow' || {
    echo "Install the shared runtime dependencies, including combiner-mcp, before submitting." >&2
    exit 1
}

PORT=$((20000 + RANDOM % 20000))
export OLLAMA_HOST=127.0.0.1:$PORT
OLLAMA_HOST=$OLLAMA_HOST "$OLLAMA" serve > "logs/ollama-$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until curl -sf "http://127.0.0.1:$PORT/api/version" > /dev/null; do
    kill -0 $SERVER 2>/dev/null || { echo "ollama exited"; tail -20 "logs/ollama-$SLURM_JOB_ID.log"; exit 1; }
    sleep 2
done

models=("$OLLAMA_SMALL_MODEL" "$OLLAMA_MEDIUM_MODEL" "$OLLAMA_LARGE_MODEL" "$SUPERVISOR_MODEL")
for arg in "$@"; do
    if [[ "$arg" == --combiner ]]; then
        models+=("$COMBINER_MODEL")
        break
    fi
done
for m in "${models[@]}"; do
    OLLAMA_HOST=$OLLAMA_HOST "$OLLAMA" pull "$m"
    curl -sf "http://127.0.0.1:$PORT/api/generate" \
        -d "{\"model\": \"$m\", \"prompt\": \"hi\", \"stream\": false, \"think\": false}" > /dev/null
done
OLLAMA_HOST=$OLLAMA_HOST "$OLLAMA" ps

"$PY" -m warmstart.online_eval "$@"
