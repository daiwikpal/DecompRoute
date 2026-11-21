#!/bin/bash
# Serve the planner with Ollama on one GPU and decompose the pool.
#
# Submit from router/ (arguments go to warmstart.decompose_pool):
#   sbatch scripts/pace/decompose.sbatch --limit 50 --out data/pilot/plans.jsonl
#   sbatch scripts/pace/decompose.sbatch
# The run resumes, so resubmit the same command if the job hits its time limit.
#
# Environment overrides:
#   OLLAMA_DIR       Ollama install directory, default $DECOMPROUTE_DATA_DIR/ollama
#   OLLAMA_MODELS    model store, default $OLLAMA_DIR/models
#   DECOMP_MODEL     planner model tag, default qwen2.5:3b
#   DECOMPOSE_OLLAMA_NUM_PARALLEL / DECOMP_WORKERS   concurrent sequences / client requests, default 8
#   DECOMPOSE_OLLAMA_CONTEXT_LENGTH   context length, default 8192
#SBATCH -J dr-decompose
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH -o logs/decompose-%j.out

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
export DECOMP_MODEL=${DECOMP_MODEL:-qwen2.5:3b}
export OLLAMA_NUM_PARALLEL=${DECOMPOSE_OLLAMA_NUM_PARALLEL:-8}
# Per-sequence context. The planner prompt is ~1.2k tokens, HotpotQA queries up
# to ~1.5k more, plus up to 1k of output. Ollama truncates silently past this.
export OLLAMA_CONTEXT_LENGTH=${DECOMPOSE_OLLAMA_CONTEXT_LENGTH:-8192}
export OLLAMA_KEEP_ALIVE=-1
PORT=$((20000 + RANDOM % 20000))
export OLLAMA_HOST=127.0.0.1:$PORT
export DECOMP_BASE_URL=http://127.0.0.1:$PORT/v1

cd "$SLURM_SUBMIT_DIR"
echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-?} model=$DECOMP_MODEL port=$PORT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"$OLLAMA" serve > "logs/ollama-$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until curl -sf "http://127.0.0.1:$PORT/api/version" > /dev/null; do
    kill -0 $SERVER 2>/dev/null || { echo "ollama exited"; tail -20 "logs/ollama-$SLURM_JOB_ID.log"; exit 1; }
    sleep 2
done
"$OLLAMA" pull "$DECOMP_MODEL"
# Load the model before timing starts.
curl -sf "http://127.0.0.1:$PORT/api/generate" -d "{\"model\": \"$DECOMP_MODEL\", \"prompt\": \"hi\", \"stream\": false}" > /dev/null
"$OLLAMA" ps

python -m warmstart.decompose_pool --workers "${DECOMP_WORKERS:-$OLLAMA_NUM_PARALLEL}" "$@"
