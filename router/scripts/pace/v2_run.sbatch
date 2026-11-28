#!/bin/bash
# v2 full runs: decompose the whole v2 pool or run one swap shard.
# Works on 1..N GPUs of any type; Ollama (one server, all allocated GPUs)
# splits models across them.
#
# Defaults below make a bare `sbatch` work; everything is overridable via
# sbatch CLI flags (-p/-c/--mem/-t/--gres/-C) or env (V2_* overrides).
#
# Submit from router/. Shard copies share a job name; an in-script guard
# (lowest RUNNING job id wins, pending siblings cancelled) ensures two
# copies of the same shard never run concurrently — no Slurm deps needed.
# A later start just resumes via the sqlite cache, then exits fast.
#
#   # 1x 80GB GPU (H100/H200/A100-80GB), ice-gpu:
#   sbatch -C "H100|H200|A100-80GB" -J dr-v2-s0 \
#       --export=ALL,V2_MODE=swaps,V2_SHARD=0/5,V2_OUT=data/v2/swaps/shard0.jsonl \
#       scripts/pace/v2_run.sbatch
#
#   # same on coc-gpu (80GB A100 feature name is A100-80GB):
#   sbatch -p coc-gpu -C "A100-80GB" -J dr-v2-s0 \
#       --export=ALL,V2_MODE=swaps,V2_SHARD=0/5,V2_OUT=data/v2/swaps/shard0.jsonl \
#       scripts/pace/v2_run.sbatch
#
#   # 2x 48GB GPUs (L40S or A40), ice-gpu or coc-gpu:
#   sbatch -p ice-gpu --gres=gpu:2 -C "L40S|A40" -J dr-v2-s0 \
#       --export=ALL,V2_MODE=swaps,V2_SHARD=0/5,V2_OUT=data/v2/swaps/shard0.jsonl \
#       scripts/pace/v2_run.sbatch
#   sbatch -p coc-gpu --gres=gpu:2 -C "L40S|A40" -J dr-v2-s0 \
#       --export=ALL,V2_MODE=swaps,V2_SHARD=0/5,V2_OUT=data/v2/swaps/shard0.jsonl \
#       scripts/pace/v2_run.sbatch
#
#   # 4x 24GB RTX 6000 (96GB total), ice-gpu or coc-gpu:
#   sbatch -p ice-gpu --gres=gpu:4 -C "RTX6000" -J dr-v2-s0 \
#       --export=ALL,V2_MODE=swaps,V2_SHARD=0/5,V2_OUT=data/v2/swaps/shard0.jsonl \
#       scripts/pace/v2_run.sbatch
#
#   # decompose (>=20GB total VRAM suffices):
#   sbatch -C "H100|H200|A100-80GB" \
#       --export=ALL,V2_MODE=decompose scripts/pace/v2_run.sbatch
#
# V100 nodes are excluded: 2x16GB cannot hold the three tiers.
# Resumable: resubmit the same command if it hits the time limit.
#SBATCH -J dr-v2
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 2:30:00
#SBATCH -o logs/v2-%j.out

set -euo pipefail

REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"
PY="$REPO_ROOT/.venv/bin/python"
V2_MODE="${V2_MODE:?set V2_MODE=decompose|swaps}"

# ---- GPU inventory + memory guardrails -------------------------------------
mapfile -t GPUMEM < <(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
N_GPUS=${#GPUMEM[@]}
if (( N_GPUS == 0 )); then
    echo "no GPUs visible to this job" >&2; exit 1
fi
MIN_MEM=${GPUMEM[0]}
TOT_MEM=0
for m in "${GPUMEM[@]}"; do
    TOT_MEM=$((TOT_MEM + m))
    (( m < MIN_MEM )) && MIN_MEM=$m
done
echo "gpus=$N_GPUS mem_mib=${GPUMEM[*]} total_mib=$TOT_MEM"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if [[ "$V2_MODE" == "swaps" ]] && (( TOT_MEM < 76800 )); then
    echo "swaps needs ~75GB total VRAM for the three tiers; have ${TOT_MEM}MiB" >&2
    exit 1
elif [[ "$V2_MODE" == "decompose" ]] && (( TOT_MEM < 20480 )); then
    echo "decompose needs ~20GB total VRAM; have ${TOT_MEM}MiB" >&2
    exit 1
elif [[ "$V2_MODE" == "smoke" ]] && (( TOT_MEM < 40960 )); then
    echo "smoke needs ~40GB total VRAM (small tier set + gemma4:12b); have ${TOT_MEM}MiB" >&2
    exit 1
fi

# ---- scale concurrency to the smallest GPU ----------------------------------
if   (( MIN_MEM >= 80000 )); then DEF_PAR=8;  DEF_WORKERS=16
elif (( MIN_MEM >= 40000 )); then DEF_PAR=4;  DEF_WORKERS=8
else                            DEF_PAR=2;  DEF_WORKERS=4
fi
export OLLAMA_NUM_PARALLEL=${V2_OLLAMA_NUM_PARALLEL:-$DEF_PAR}
SWAP_WORKERS=${SWAP_WORKERS:-$DEF_WORKERS}
echo "ollama_num_parallel=$OLLAMA_NUM_PARALLEL swap_workers=$SWAP_WORKERS (min_gpu_mib=$MIN_MEM)"

# If a single GPU cannot hold the largest model (~24GB q4 + KV), spread
# across GPUs (Ollama >=0.9 supports OLLAMA_SCHED_SPREAD; ours is 0.40.9).
if (( N_GPUS > 1 && MIN_MEM < 32768 )); then
    export OLLAMA_SCHED_SPREAD=1
    echo "OLLAMA_SCHED_SPREAD=1 (min gpu ${MIN_MEM}MiB < 32GiB)"
fi

export OLLAMA_DIR=${OLLAMA_DIR:-$HOME/scratch/ollama}
OLLAMA="$OLLAMA_DIR/bin/ollama"
export OLLAMA_MODELS=${OLLAMA_MODELS:-$OLLAMA_DIR/models}
export HF_HOME=${HF_HOME:-$HOME/scratch/huggingface}
if [[ "$V2_MODE" == "smoke" ]]; then
    export OLLAMA_SMALL_MODEL=${SWAP_SMALL_MODEL:-qwen3:1.7b}
    export OLLAMA_MEDIUM_MODEL=${SWAP_MEDIUM_MODEL:-qwen3:4b-q4_K_M}
    export OLLAMA_LARGE_MODEL=${SWAP_LARGE_MODEL:-qwen3:8b}
    export SUPERVISOR_MODEL=${SUPERVISOR_MODEL:-gemma4:12b}
else
    export OLLAMA_SMALL_MODEL=${SWAP_SMALL_MODEL:-qwen3:4b-q4_K_M}
    export OLLAMA_MEDIUM_MODEL=${SWAP_MEDIUM_MODEL:-qwen3:14b-q4_K_M}
    export OLLAMA_LARGE_MODEL=${SWAP_LARGE_MODEL:-qwen3:32b-q4_K_M}
fi
export DECOMP_MODEL=${DECOMP_MODEL:-qwen2.5:14b}
export OLLAMA_CONTEXT_LENGTH=${V2_OLLAMA_CONTEXT_LENGTH:-8192}
export OLLAMA_MAX_LOADED_MODELS=4
export OLLAMA_KEEP_ALIVE=-1
export GENERATION_NUM_CTX=8192
export GENERATION_MAX_TOKENS=2048

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data/v2/swaps
echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-?} mode=$V2_MODE job=$SLURM_JOB_NAME"

# ---- sibling guard: only the lowest RUNNING job id proceeds ---------------
others=$(squeue -h -u "$USER" -n "$SLURM_JOB_NAME" -t RUNNING -o %i | grep -vx "$SLURM_JOB_ID" || true)
lowest_ours=$SLURM_JOB_ID
for o in $others; do (( o < lowest_ours )) && lowest_ours=$o; done
if [[ "$lowest_ours" != "$SLURM_JOB_ID" ]]; then
    echo "sibling job $lowest_ours already running $SLURM_JOB_NAME; exiting"
    exit 0
fi
# we are the eldest runner: drop queued copies of this shard
scancel -u "$USER" --name="$SLURM_JOB_NAME" --state=PENDING 2>/dev/null || true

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

warm() {
    OLLAMA_HOST=$OLLAMA_HOST "$OLLAMA" pull "$1" > /dev/null
    curl -sf "http://127.0.0.1:$PORT/api/generate" \
        -d "{\"model\": \"$1\", \"prompt\": \"hi\", \"stream\": false, \"think\": false}" > /dev/null
}

if [[ "$V2_MODE" == "decompose" ]]; then
    warm "$DECOMP_MODEL"
    OLLAMA_HOST=$OLLAMA_HOST "$OLLAMA" ps
    "$PY" -m warmstart.decompose_pool --pool data/v2/pool.jsonl \
        --out data/v2/plans.jsonl --workers "${DECOMP_WORKERS:-$OLLAMA_NUM_PARALLEL}"
elif [[ "$V2_MODE" == "swaps" ]]; then
    warm "$OLLAMA_LARGE_MODEL"
    warm "$OLLAMA_MEDIUM_MODEL"
    warm "$OLLAMA_SMALL_MODEL"
    OLLAMA_HOST=$OLLAMA_HOST "$OLLAMA" ps
    OUT=${V2_OUT:-data/v2/swaps/shard.jsonl}
    "$PY" -m warmstart.swap_runs --backend real --full-tiers small,medium \
        --plans data/v2/plans.jsonl \
        --out "$OUT" --cache "${OUT%.jsonl}.sqlite" \
        ${V2_SHARD:+--shard "$V2_SHARD"} \
        --workers "$SWAP_WORKERS" \
        --endpoints "large=http://127.0.0.1:$PORT,medium=http://127.0.0.1:$PORT,small=http://127.0.0.1:$PORT"
    # drop sibling copies still queued for this shard
    scancel --name="$SLURM_JOB_NAME" --state=PENDING -u "$USER" 2>/dev/null || true
elif [[ "$V2_MODE" == "smoke" ]]; then
    # supervisor-update smoke test: small tier set + gemma4:12b reviewer on
    # one <=48GB GPU; lam=1.0 pushes routing to small so escalation fires.
    warm "$OLLAMA_LARGE_MODEL"
    warm "$OLLAMA_MEDIUM_MODEL"
    warm "$OLLAMA_SMALL_MODEL"
    warm "$SUPERVISOR_MODEL"
    OLLAMA_HOST=$OLLAMA_HOST "$OLLAMA" ps
    mkdir -p data/v2/smoke
    PYTHONPATH="$REPO_ROOT/decomposer:$REPO_ROOT/executor:$PYTHONPATH"     OLLAMA_SMALL_ENDPOINT="http://127.0.0.1:$PORT"     OLLAMA_MEDIUM_ENDPOINT="http://127.0.0.1:$PORT"     OLLAMA_LARGE_ENDPOINT="http://127.0.0.1:$PORT"     SUPERVISOR_ENABLED=true     "$PY" -m warmstart.online_eval --mode adaptive --escalation on --alpha 0         --lam "${V2_LAM:-1.0}" --split all --limit 4         --plans data/v2/smoke/plans.jsonl         --bandit-dir data/bandit --features-dir data/features         --out data/v2/smoke/eval.jsonl         --checkpoint-dir data/v2/smoke/router
    scancel --name="$SLURM_JOB_NAME" --state=PENDING -u "$USER" 2>/dev/null || true
else
    echo "unknown V2_MODE=$V2_MODE" >&2; exit 2
fi

echo "v2 $V2_MODE done"
