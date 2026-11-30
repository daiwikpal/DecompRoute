#!/bin/bash
# Submit from router/: workshop_eval.sbatch {plan,fixed,frozen_v1,frozen_v2,adaptive_v2}
# Submit execution jobs afterok on the one shared planner job.
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:1
#SBATCH -C H200
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -o logs/workshop-%x-%j.out
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
REPO_ROOT="$(realpath ..)"
PY="$REPO_ROOT/.venv/bin/python"
PHASE="${1:?Specify a phase}"
DATA=data/workshop_matched
export PYTHONPATH="$REPO_ROOT/decomposer:$REPO_ROOT/router/src:$REPO_ROOT/executor:$REPO_ROOT/combiner-mcp/src:$REPO_ROOT"
export HF_HOME="$HOME/scratch/huggingface" HF_HUB_OFFLINE=1
export OLLAMA_MODELS="$HOME/scratch/ollama/models"
OLLAMA="$HOME/scratch/ollama/bin/ollama"
export OLLAMA_SMALL_MODEL=qwen3:4b-q4_K_M OLLAMA_MEDIUM_MODEL=qwen3:14b-q4_K_M OLLAMA_LARGE_MODEL=qwen3:32b-q4_K_M
export SUPERVISOR_ENABLED=true SUPERVISOR_MODEL=gemma4:12b COMBINER_MODEL=qwen3:4b-instruct
export DECOMP_MODEL=qwen2.5:14b GENERATION_NUM_CTX=8192 GENERATION_MAX_TOKENS=2048
export OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_NUM_PARALLEL=4 OLLAMA_MAX_LOADED_MODELS=5 OLLAMA_KEEP_ALIVE=-1
PORT=$((20000 + RANDOM % 20000))
export OLLAMA_HOST=127.0.0.1:$PORT DECOMP_BASE_URL=http://127.0.0.1:$PORT/v1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$OLLAMA" serve >"logs/ollama-$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true' EXIT
for ((i=0; i<30; i++)); do
    curl -fsS "http://$OLLAMA_HOST/api/version" >/dev/null 2>&1 && break
    kill -0 "$SERVER"
    sleep 2
done
curl -fsS "http://$OLLAMA_HOST/api/version"
case "$PHASE" in
    plan) models=("$DECOMP_MODEL");;
    fixed) models=("$OLLAMA_SMALL_MODEL" "$OLLAMA_MEDIUM_MODEL" "$OLLAMA_LARGE_MODEL");;
    frozen_v1|frozen_v2|adaptive_v2)
        models=("$OLLAMA_SMALL_MODEL" "$OLLAMA_MEDIUM_MODEL" "$OLLAMA_LARGE_MODEL" "$SUPERVISOR_MODEL" "$COMBINER_MODEL");;
    *) echo "Unknown phase: $PHASE" >&2; exit 2;;
esac
for model in "${models[@]}"; do
    "$OLLAMA" show "$model" >/dev/null
done
if [[ "$PHASE" == plan ]]; then
    "$PY" -m warmstart.decompose_pool --pool "$DATA/pool.jsonl" \
        --out "$DATA/plans.jsonl" --workers 4 --max-subtasks 4
    test "$(wc -l < "$DATA/plans.jsonl")" -eq 250
else
    "$PY" -m warmstart.workshop_eval "$PHASE" --pool "$DATA/pool.jsonl" \
        --plans "$DATA/plans.jsonl" --out "$DATA/$PHASE.jsonl"
fi
