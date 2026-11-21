#!/usr/bin/env bash
# Set up the unified DecompRoute environment and runtime on an allocated PACE node.
# Run from the repository root or invoke this script by path from any directory.

set -Eeuo pipefail
IFS=$'\n\t'

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
MODELS_ENV="$SCRIPT_DIR/models.env"
GENERATED_ENV="$REPO_ROOT/.decomproute.env"

SKIP_MODEL_PULLS=0
SKIP_ROUTER_EMBEDDING=0
PYTHON_ONLY=0

usage() {
    cat <<'USAGE'
Usage: bash scripts/pace/setup.sh [options]

Run this script inside an allocated PACE compute job (not on a login node).
It creates/updates the shared Conda environment, installs all repository
packages, configures persistent caches, prepares Ollama, pulls required
models, caches the Router embedding model, and verifies the installation.

Options:
  --python-only             Install Python environment and packages only.
                            Skip Ollama, model pulls, and Router embedding cache.
  --skip-model-pulls        Prepare Ollama but do not pull or smoke-test LLMs.
  --skip-router-embedding   Do not download/cache the Router Hugging Face model.
  -h, --help                Show this help.

Environment overrides:
  DECOMPROUTE_DATA_DIR      Persistent PACE directory. Default: ~/scratch/decomproute
  OLLAMA_INSTALL_DIR        User-space Ollama install directory if needed.
  OLLAMA_VERSION            User-space Ollama release version (default: 0.40.16).
  ZSTD_MODULE               Optional PACE module providing zstd (default: zstd).
  ALLOW_NON_SLURM=1         Bypass the Slurm allocation check (for local testing only).
USAGE
}

log() { printf '[DecompRoute setup] %s\n' "$*"; }
warn() { printf '[DecompRoute setup] WARNING: %s\n' "$*" >&2; }
die() { printf '[DecompRoute setup] ERROR: %s\n' "$*" >&2; exit 1; }

while (($#)); do
    case "$1" in
        --python-only) PYTHON_ONLY=1 ;;
        --skip-model-pulls) SKIP_MODEL_PULLS=1 ;;
        --skip-router-embedding) SKIP_ROUTER_EMBEDDING=1 ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown option: $1 (use --help)." ;;
    esac
    shift
done

if ((PYTHON_ONLY == 1)); then
    SKIP_ROUTER_EMBEDDING=1
fi

[[ -f "$REPO_ROOT/environment.yml" ]] || die "environment.yml not found at $REPO_ROOT."
[[ -f "$REPO_ROOT/requirements.txt" ]] || die "requirements.txt not found at $REPO_ROOT."
[[ -f "$MODELS_ENV" ]] || die "Model configuration not found: $MODELS_ENV."

if [[ -z "${SLURM_JOB_ID:-}" && "${ALLOW_NON_SLURM:-0}" != "1" ]]; then
    die "No SLURM_JOB_ID detected. Start an allocated PACE compute job, enter it with srun, then rerun. For local script checks only, set ALLOW_NON_SLURM=1."
fi

# Load repository defaults without overriding values already supplied by the user.
set -a
# shellcheck disable=SC1090
source "$MODELS_ENV"
set +a

# Initialize PACE's module command in non-interactive bash when necessary.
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

# Load PACE Anaconda only when Conda is not already available.
if ! command -v conda >/dev/null 2>&1; then
    if type module >/dev/null 2>&1; then
        log "Loading PACE module: ${ANACONDA_MODULE:-anaconda3}"
        module load "${ANACONDA_MODULE:-anaconda3}" || die "Could not load ${ANACONDA_MODULE:-anaconda3}. Check 'module spider anaconda3'."
    else
        die "Conda is not on PATH and the PACE module command is unavailable. Load the Anaconda module first."
    fi
fi
command -v conda >/dev/null 2>&1 || die "Conda is still unavailable after loading Anaconda."

CONDA_BASE="$(conda info --base)"
CONDA_SH="$CONDA_BASE/etc/profile.d/conda.sh"
[[ -r "$CONDA_SH" ]] || die "Could not find Conda activation script: $CONDA_SH"
# shellcheck disable=SC1090
source "$CONDA_SH"

YAML_ENV_NAME="$(awk -F: '/^[[:space:]]*name:[[:space:]]*/ {gsub(/^[[:space:]]+|[[:space:]]+$/, "", $2); print $2; exit}' "$REPO_ROOT/environment.yml")"
ENV_NAME="$YAML_ENV_NAME"
[[ -n "$ENV_NAME" ]] || die "Could not read the Conda environment name from environment.yml."

cd "$REPO_ROOT"
if conda env list | awk 'NF && $1 !~ /^#/ {print $1}' | grep -Fxq "$ENV_NAME"; then
    log "Updating existing Conda environment: $ENV_NAME"
    conda env update --name "$ENV_NAME" --file "$REPO_ROOT/environment.yml"
else
    log "Creating Conda environment: $ENV_NAME"
    conda env create --name "$ENV_NAME" --file "$REPO_ROOT/environment.yml"
fi

conda activate "$ENV_NAME"
log "Active Python: $(python --version) ($(command -v python))"

# These components use different source layouts. In particular, the outer
# executor/ directory is not the public executor module; executor.py lives
# inside it. Make each source root explicit before runtime import checks.
PYTHON_IMPORT_PATHS=(
    "$REPO_ROOT/decomposer"
    "$REPO_ROOT/router/src"
    "$REPO_ROOT/executor"
    "$REPO_ROOT/combiner-mcp/src"
    "$REPO_ROOT"
)
# Put repository component roots first so an old PYTHONPATH cannot shadow
# the nested packages (notably the outer executor/ namespace directory).
EXTRA_PYTHONPATH=()
if [[ -n "${PYTHONPATH:-}" ]]; then
    IFS=: read -r -a _existing_python_paths <<< "$PYTHONPATH"
    for _existing_path in "${_existing_python_paths[@]}"; do
        [[ -n "$_existing_path" ]] || continue
        _is_component_path=0
        for _component_path in "${PYTHON_IMPORT_PATHS[@]}"; do
            if [[ "$_existing_path" == "$_component_path" ]]; then
                _is_component_path=1
                break
            fi
        done
        (( _is_component_path == 1 )) || EXTRA_PYTHONPATH+=("$_existing_path")
    done
fi
PYTHONPATH="$(IFS=:; printf '%s' "${PYTHON_IMPORT_PATHS[*]}")"
if ((${#EXTRA_PYTHONPATH[@]})); then
    PYTHONPATH+=":$(IFS=:; printf '%s' "${EXTRA_PYTHONPATH[*]}")"
fi
export PYTHONPATH

log "Installing all component dependencies from root requirements.txt"
python -m pip install --upgrade pip
python -m pip install -r "$REPO_ROOT/requirements.txt"

log "Registering Jupyter kernel: $ENV_NAME"
python -m ipykernel install --user --name "$ENV_NAME" --display-name "DecompRoute"

log "Checking Python dependency consistency"
python -m pip check

log "Checking component and integration imports"
python "$SCRIPT_DIR/check_imports.py"

# Validate committed Router artifacts before starting model downloads. This
# avoids pulling several GB of weights only to fail on a missing checkpoint.
if [[ ! -f "$REPO_ROOT/router/data/bandit/linucb.npz" || ! -f "$REPO_ROOT/router/data/bandit/results.json" || ! -f "$REPO_ROOT/router/data/features/featurizer.npz" ]]; then
    die "Router inference artifacts are incomplete. Expected router/data/bandit/linucb.npz, router/data/bandit/results.json, and router/data/features/featurizer.npz."
fi

# Require the persistent scratch filesystem by default; do not silently put
# multi-GB model files in a small home directory.
if [[ -z "${DECOMPROUTE_DATA_DIR:-}" && ! -d "$HOME/scratch" ]]; then
    die "'$HOME/scratch' does not exist. Set DECOMPROUTE_DATA_DIR to your approved persistent PACE storage path and rerun."
fi
DECOMPROUTE_DATA_DIR="${DECOMPROUTE_DATA_DIR:-$HOME/scratch/decomproute}"
mkdir -p "$DECOMPROUTE_DATA_DIR"

OLLAMA_MODELS="${OLLAMA_MODELS:-$DECOMPROUTE_DATA_DIR/ollama_models}"
HF_HOME="${HF_HOME:-$DECOMPROUTE_DATA_DIR/huggingface}"
HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
SENTENCE_TRANSFORMERS_HOME="${SENTENCE_TRANSFORMERS_HOME:-$HF_HOME/sentence-transformers}"
XDG_CACHE_HOME="${XDG_CACHE_HOME:-$DECOMPROUTE_DATA_DIR/cache}"

mkdir -p "$OLLAMA_MODELS" "$HF_HOME" "$HF_HUB_CACHE" \
    "$SENTENCE_TRANSFORMERS_HOME" "$XDG_CACHE_HOME" \
    "$DECOMPROUTE_DATA_DIR/logs"

export DECOMPROUTE_DATA_DIR OLLAMA_MODELS HF_HOME HF_HUB_CACHE
export SENTENCE_TRANSFORMERS_HOME XDG_CACHE_HOME DECOMP_BASE_URL
export DECOMP_MODEL OLLAMA_SMALL_MODEL OLLAMA_MEDIUM_MODEL OLLAMA_LARGE_MODEL
export COMBINER_MODEL SUPERVISOR_MODEL OLLAMA_HOST OLLAMA_CONTEXT_LENGTH
export OLLAMA_MAX_LOADED_MODELS OLLAMA_NUM_PARALLEL GENERATION_NUM_CTX
export GENERATION_MAX_TOKENS SUPERVISOR_MAX_TOKENS SUPERVISOR_ENABLED

# Ensure the Ollama host has a URL form for HTTP checks.
if [[ "$OLLAMA_HOST" == http://* || "$OLLAMA_HOST" == https://* ]]; then
    OLLAMA_API_BASE="${OLLAMA_HOST%/}"
    OLLAMA_HOST_VALUE="${OLLAMA_HOST#*://}"
else
    OLLAMA_HOST_VALUE="$OLLAMA_HOST"
    OLLAMA_API_BASE="http://$OLLAMA_HOST"
fi
OLLAMA_HOST="$OLLAMA_HOST_VALUE"
DECOMP_BASE_URL="${DECOMP_BASE_URL:-$OLLAMA_API_BASE/v1}"
export OLLAMA_HOST DECOMP_BASE_URL

# Record resolved settings so the notebook/kernel can load the exact same
# configuration even though a setup script cannot mutate its parent shell.
write_runtime_env() {
    local out="$1"
    python - "$out" <<'PY'
import os
import shlex
import sys

keys = [
    "DECOMPROUTE_DATA_DIR", "OLLAMA_MODELS", "HF_HOME", "HF_HUB_CACHE",
    "SENTENCE_TRANSFORMERS_HOME", "XDG_CACHE_HOME", "OLLAMA_HOST",
    "DECOMP_BASE_URL", "DECOMP_MODEL", "OLLAMA_SMALL_MODEL",
    "OLLAMA_MEDIUM_MODEL", "OLLAMA_LARGE_MODEL", "COMBINER_MODEL",
    "SUPERVISOR_MODEL", "OLLAMA_CONTEXT_LENGTH", "GENERATION_NUM_CTX",
    "OLLAMA_MAX_LOADED_MODELS", "OLLAMA_NUM_PARALLEL", "GENERATION_MAX_TOKENS",
    "SUPERVISOR_MAX_TOKENS", "SUPERVISOR_ENABLED", "OLLAMA_BIN",
    "OLLAMA_MODULE", "OLLAMA_VERSION", "PYTHONPATH", "PATH", "LD_LIBRARY_PATH",
]
with open(sys.argv[1], "w", encoding="utf-8") as f:
    f.write("# Generated by scripts/pace/setup.sh. Do not commit this file.\n")
    for key in keys:
        value = os.environ.get(key)
        if value is not None:
            f.write(f"export {key}={shlex.quote(value)}\n")
PY
    chmod 600 "$out"
}

OLLAMA_BIN=""
if ((PYTHON_ONLY == 0)); then
    command -v curl >/dev/null 2>&1 || die "curl is required for Ollama API checks and model downloads."

    # Prefer an already-installed PACE/user-space binary; otherwise try the
    # PACE module, then install the official release under persistent storage.
    if [[ -n "${OLLAMA_BIN_OVERRIDE:-}" && -x "$OLLAMA_BIN_OVERRIDE" ]]; then
        OLLAMA_BIN="$OLLAMA_BIN_OVERRIDE"
    elif [[ -x "$DECOMPROUTE_DATA_DIR/ollama/bin/ollama" ]]; then
        OLLAMA_BIN="$DECOMPROUTE_DATA_DIR/ollama/bin/ollama"
    elif [[ "${OLLAMA_MODULE:-}" != "__skip__" && -x "$HOME/scratch/ollama/bin/ollama" ]]; then
        OLLAMA_BIN="$HOME/scratch/ollama/bin/ollama"
    elif [[ "${OLLAMA_MODULE:-}" != "__skip__" ]] && command -v ollama >/dev/null 2>&1; then
        OLLAMA_BIN="$(command -v ollama)"
    else
        if type module >/dev/null 2>&1 \
            && [[ -n "${OLLAMA_MODULE:-}" ]] \
            && [[ "$OLLAMA_MODULE" != "__skip__" ]]; then
            log "Trying PACE Ollama module: $OLLAMA_MODULE"
            module load "$OLLAMA_MODULE" || warn "Could not load $OLLAMA_MODULE; trying user-space installation."
        elif [[ "${OLLAMA_MODULE:-}" == "__skip__" ]]; then
            log "Skipping the PACE Ollama module; using the user-space installation fallback."
        fi
        if [[ "${OLLAMA_MODULE:-}" != "__skip__" ]] && command -v ollama >/dev/null 2>&1; then
            OLLAMA_BIN="$(command -v ollama)"
        else
            OLLAMA_INSTALL_DIR="${OLLAMA_INSTALL_DIR:-$DECOMPROUTE_DATA_DIR/ollama}"
            mkdir -p "$OLLAMA_INSTALL_DIR"
            if ! command -v zstd >/dev/null 2>&1 && type module >/dev/null 2>&1; then
                module load "${ZSTD_MODULE:-zstd}" || true
            fi
            command -v zstd >/dev/null 2>&1 || die "Ollama is not installed and zstd is unavailable. Load the PACE Ollama module or an approved zstd module, then rerun."
            log "Installing Ollama into user storage: $OLLAMA_INSTALL_DIR"
            # Stream the release into the persistent install directory rather
            # than filling node-local /tmp with the >1 GB compressed archive.
            curl --fail --location --retry 3 \
                "${OLLAMA_RELEASE_URL:-https://github.com/ollama/ollama/releases/download/v${OLLAMA_VERSION:-0.40.16}/ollama-linux-amd64.tar.zst}" \
                | zstd -dc \
                | tar -xf - -C "$OLLAMA_INSTALL_DIR"
            [[ -x "$OLLAMA_INSTALL_DIR/bin/ollama" ]] || die "Ollama archive did not contain bin/ollama. Check the release archive and OLLAMA_INSTALL_DIR."
            OLLAMA_BIN="$OLLAMA_INSTALL_DIR/bin/ollama"
        fi
    fi

    [[ -x "$OLLAMA_BIN" ]] || die "Ollama binary is not executable: $OLLAMA_BIN"
    export OLLAMA_BIN
    OLLAMA_BIN_DIR="$(dirname -- "$OLLAMA_BIN")"
    case ":$PATH:" in
        *":$OLLAMA_BIN_DIR:"*) ;;
        *) PATH="$OLLAMA_BIN_DIR:$PATH" ;;
    esac
    export PATH
    "$OLLAMA_BIN" --version >/dev/null || die "Ollama binary failed its version check: $OLLAMA_BIN"
    log "Ollama binary: $OLLAMA_BIN"

    if ! command -v nvidia-smi >/dev/null 2>&1; then
        warn "nvidia-smi is not available. Ollama may run CPU-only; verify you are inside a GPU allocation."
    else
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
    fi

    if ! curl --silent --fail "$OLLAMA_API_BASE/api/version" >/dev/null; then
        LOG_FILE="$DECOMPROUTE_DATA_DIR/logs/ollama-${SLURM_JOB_ID:-manual}.log"
        log "Starting Ollama server at $OLLAMA_API_BASE"
        OLLAMA_HOST="$OLLAMA_HOST" OLLAMA_MODELS="$OLLAMA_MODELS" \
            OLLAMA_CONTEXT_LENGTH="$OLLAMA_CONTEXT_LENGTH" \
            OLLAMA_MAX_LOADED_MODELS="$OLLAMA_MAX_LOADED_MODELS" \
            OLLAMA_NUM_PARALLEL="$OLLAMA_NUM_PARALLEL" \
            nohup "$OLLAMA_BIN" serve >"$LOG_FILE" 2>&1 </dev/null &
        echo "$!" > "$DECOMPROUTE_DATA_DIR/ollama.pid"

        ready=0
        for _ in $(seq 1 60); do
            if curl --silent --fail --connect-timeout 2 --max-time 4 "$OLLAMA_API_BASE/api/version" >/dev/null; then
                ready=1
                break
            fi
            sleep 2
        done
        if ((ready == 0)); then
            tail -40 "$LOG_FILE" >&2 || true
            die "Ollama did not become ready. Inspect $LOG_FILE."
        fi
    else
        log "Reusing Ollama API already available at $OLLAMA_API_BASE"
    fi

    if ((SKIP_MODEL_PULLS == 0)); then
        required_models=(
            "$DECOMP_MODEL"
            "$OLLAMA_SMALL_MODEL"
            "$OLLAMA_MEDIUM_MODEL"
            "$OLLAMA_LARGE_MODEL"
            "$COMBINER_MODEL"
            "$SUPERVISOR_MODEL"
        )
        declare -A seen_models=()
        for model in "${required_models[@]}"; do
            [[ -n "$model" ]] || die "A required model tag is empty. Check $MODELS_ENV."
            if [[ -n "${seen_models[$model]:-}" ]]; then
                continue
            fi
            seen_models["$model"]=1
            log "Pulling/verifying model: $model"
            OLLAMA_HOST="$OLLAMA_HOST" "$OLLAMA_BIN" pull "$model"
        done

        log "Running a small inference smoke test for each unique model"
        for model in "${!seen_models[@]}"; do
            response_file="$(mktemp)"
            payload="$(printf '{"model":"%s","prompt":"Reply with READY only.","stream":false,"think":false,"options":{"num_ctx":%s,"num_predict":12}}' "$model" "$GENERATION_NUM_CTX")"
            if ! curl --silent --show-error --fail --connect-timeout 5 --max-time 300 \
                -H 'Content-Type: application/json' \
                "$OLLAMA_API_BASE/api/generate" \
                -d "$payload" > "$response_file"; then
                rm -f "$response_file"
                die "Ollama inference smoke test failed for $model."
            fi
            python - "$response_file" "$model" <<'PY'
import json, sys
path, model = sys.argv[1], sys.argv[2]
with open(path, encoding="utf-8") as f:
    payload = json.load(f)
if not str(payload.get("response", "")).strip():
    raise SystemExit(f"Ollama returned an empty response for {model}.")
print(f"  {model}: OK")
PY
            rm -f "$response_file"
        done
    else
        log "Skipping model pulls and inference smoke tests (--skip-model-pulls)."
    fi

    "$OLLAMA_BIN" list
    "$OLLAMA_BIN" ps || true
else
    log "Python-only mode: skipping Ollama installation/start, model pulls, and model checks."
fi

# Pre-cache the exact Router embedding revision used by the committed featurizer.
if ((SKIP_ROUTER_EMBEDDING == 0)); then
    log "Caching the Router's pinned Hugging Face embedding model"
    python - <<'PY'
from pathlib import Path
import os
import numpy as np
from huggingface_hub import snapshot_download
from router.featurizer import Featurizer

root = Path.cwd()
featurizer_path = root / "router" / "data" / "features" / "featurizer.npz"
with np.load(featurizer_path, allow_pickle=False) as z:
    model_name = str(z["embed_model"])
    revision = str(z["embed_revision"])

snapshot = snapshot_download(repo_id=model_name, revision=revision)
print(f"  Cached {model_name}@{revision}: {snapshot}")
os.environ["HF_HUB_OFFLINE"] = "1"

# Run the real inference-time transform once to verify the artifact, cache,
# model revision, PCA/scaler dimensions, and CPU embedder all agree.
featurizer = Featurizer.load(featurizer_path)
features = featurizer.transform(
    "DecompRoute setup verification",
    [{
        "id": "setup-check",
        "description": "Verify the Router embedding model and fitted feature transform.",
        "reach": 1.0,
        "is_bottleneck": True,
        "is_terminal": True,
        "depends_on": [],
    }],
)
if features.shape != (1, len(featurizer.feature_names)):
    raise SystemExit(f"Unexpected Router feature shape: {features.shape}")
print(f"  Router embedding/feature transform: OK ({features.shape[1]} features)")

from router import Router
router = Router.load()
print(f"  Router checkpoint: OK (tiers={router.bandit.tiers}, lambda={router.lam})")
PY
else
    log "Skipping Router embedding cache (--skip-router-embedding)."
fi

# Write the exact environment needed by later notebook/kernel processes.
write_runtime_env "$GENERATED_ENV"

# Record a small machine-readable setup report for reproducibility.
python - "$DECOMPROUTE_DATA_DIR/logs/setup-${SLURM_JOB_ID:-manual}.json" <<'PY'
import json, os, platform, subprocess, sys
from datetime import datetime, timezone

report = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "hostname": platform.node(),
    "python": sys.version,
    "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "ollama_host": os.environ.get("OLLAMA_HOST"),
    "ollama_models_dir": os.environ.get("OLLAMA_MODELS"),
    "ollama_module": os.environ.get("OLLAMA_MODULE"),
    "ollama_version_target": os.environ.get("OLLAMA_VERSION"),
    "models": {
        key: os.environ.get(key) for key in (
            "DECOMP_MODEL", "OLLAMA_SMALL_MODEL", "OLLAMA_MEDIUM_MODEL",
            "OLLAMA_LARGE_MODEL", "COMBINER_MODEL", "SUPERVISOR_MODEL",
        )
    },
}
try:
    report["ollama_version"] = subprocess.run(
        [os.environ["OLLAMA_BIN"], "--version"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
except Exception as exc:
    report["ollama_version_error"] = str(exc)
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
    f.write("\n")
print(f"Setup report: {sys.argv[1]}")
PY

cat <<EOF

============================================================
DecompRoute setup finished.

Repository:       $REPO_ROOT
Conda environment: $ENV_NAME
Persistent data:  $DECOMPROUTE_DATA_DIR
Ollama models:    $OLLAMA_MODELS
HF cache:         $HF_HOME
Runtime env file: $GENERATED_ENV

For each new shell on the allocated compute node:
  module load ${ANACONDA_MODULE:-anaconda3}
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "$ENV_NAME"
  source "$GENERATED_ENV"

Then open Orchestration.ipynb with the DecompRoute kernel.
The Ollama daemon runs only for the lifetime of this compute allocation.
============================================================

EOF
