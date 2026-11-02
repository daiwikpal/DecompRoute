#!/bin/bash
# Serve the planner with Ollama on one GPU and decompose the pool.
#
# Submit from router/ (arguments go to warmstart.decompose_pool):
#   sbatch scripts/pace/decompose.sbatch --limit 50 --out data/pilot/plans.jsonl
#   sbatch scripts/pace/decompose.sbatch
# The run resumes, so resubmit the same command if the job hits its time limit.
#
# Environment overrides:
#   OLLAMA_DIR       Ollama install (bin/ollama, lib/ollama), default ~/scratch/ollama
#   OLLAMA_MODELS    model store, default $OLLAMA_DIR/models
#   DECOMP_MODEL     planner model tag, default qwen2.5:3b
#   OLLAMA_NUM_PARALLEL / DECOMP_WORKERS   concurrent sequences / client requests, default 8
#SBATCH -J dr-decompose
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH -o logs/decompose-%j.out

set -euo pipefail

OLLAMA_DIR=${OLLAMA_DIR:-$HOME/scratch/ollama}
export OLLAMA_MODELS=${OLLAMA_MODELS:-$OLLAMA_DIR/models}
export DECOMP_MODEL=${DECOMP_MODEL:-qwen2.5:3b}
export OLLAMA_NUM_PARALLEL=${OLLAMA_NUM_PARALLEL:-8}
# Per-sequence context. The planner prompt is ~1.2k tokens, HotpotQA queries up
# to ~1.5k more, plus up to 1k of output. Ollama truncates silently past this.
export OLLAMA_CONTEXT_LENGTH=${OLLAMA_CONTEXT_LENGTH:-8192}
export OLLAMA_KEEP_ALIVE=-1
PORT=$((20000 + RANDOM % 20000))
export OLLAMA_HOST=127.0.0.1:$PORT
export DECOMP_BASE_URL=http://127.0.0.1:$PORT/v1

cd "$SLURM_SUBMIT_DIR"
echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-?} model=$DECOMP_MODEL port=$PORT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"$OLLAMA_DIR/bin/ollama" serve > "logs/ollama-$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until curl -sf "http://127.0.0.1:$PORT/api/version" > /dev/null; do
    kill -0 $SERVER 2>/dev/null || { echo "ollama exited"; tail -20 "logs/ollama-$SLURM_JOB_ID.log"; exit 1; }
    sleep 2
done
"$OLLAMA_DIR/bin/ollama" pull "$DECOMP_MODEL"
# Load the model before timing starts.
curl -sf "http://127.0.0.1:$PORT/api/generate" -d "{\"model\": \"$DECOMP_MODEL\", \"prompt\": \"hi\", \"stream\": false}" > /dev/null
"$OLLAMA_DIR/bin/ollama" ps

../.venv/bin/python -m warmstart.decompose_pool --workers "${DECOMP_WORKERS:-$OLLAMA_NUM_PARALLEL}" "$@"
