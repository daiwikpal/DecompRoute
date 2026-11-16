"""Model configuration and bounded supervisor/escalation defaults."""

from __future__ import annotations

import math
import os


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().casefold() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    value = float(os.getenv(name, str(default)))
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, non-negative number.")
    return value


def _env_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return value


MODEL_BY_TIER = {
    "small": os.getenv("OLLAMA_SMALL_MODEL", "qwen3:4b-q4_K_M"),
    "medium": os.getenv("OLLAMA_MEDIUM_MODEL", "qwen3:14b-q4_K_M"),
    "large": os.getenv("OLLAMA_LARGE_MODEL", "qwen3:32b-q4_K_M"),
}

TIER_WEIGHTS = {
    "small": float(os.getenv("ENSEMBLE_SMALL_WEIGHT", "1.0")),
    "medium": float(os.getenv("ENSEMBLE_MEDIUM_WEIGHT", "2.0")),
    "large": float(os.getenv("ENSEMBLE_LARGE_WEIGHT", "3.0")),
}

LOW_CONFIDENCE_THRESHOLD = float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.55"))
HIGH_CONFIDENCE_THRESHOLD = float(os.getenv("HIGH_CONFIDENCE_THRESHOLD", "0.90"))

if any(not math.isfinite(weight) or weight <= 0 for weight in TIER_WEIGHTS.values()):
    raise ValueError("Ensemble weights must be finite and positive.")

if not (0.0 <= LOW_CONFIDENCE_THRESHOLD < HIGH_CONFIDENCE_THRESHOLD <= 1.0):
    raise ValueError("Confidence thresholds must satisfy 0 <= low < high <= 1.")

# Tuple created for tier sequence during escalations.
TIERS = ("small", "medium", "large")
TIER_ORDER = (*TIERS, "ensemble")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "127.0.0.1:11434")
if not OLLAMA_HOST.startswith(("http://", "https://")):
    OLLAMA_HOST = f"http://{OLLAMA_HOST}"

OLLAMA_TIMEOUT_S = _env_float("OLLAMA_TIMEOUT_S", 300.0)
TEMPERATURE = float(os.getenv("GENERATION_TEMPERATURE", "0.0"))
MAX_TOKENS = int(os.getenv("GENERATION_MAX_TOKENS", "2048"))
NUM_CTX = int(os.getenv("GENERATION_NUM_CTX", "8192"))

# Reuse the Combiner's Qwen model for semantic review by default. Set
# SUPERVISOR_MODEL explicitly only when a different reviewer model is desired.
COMBINER_MODEL = os.getenv("COMBINER_MODEL", "qwen3:4b-instruct")
SUPERVISOR_ENABLED = _env_bool("SUPERVISOR_ENABLED", True)
SUPERVISOR_MODEL = os.getenv("SUPERVISOR_MODEL") or COMBINER_MODEL
SUPERVISOR_MAX_TOKENS = _env_int("SUPERVISOR_MAX_TOKENS", 512)

# Hard execution budgets. Preflight also reserves the semantic review call;
# ensemble reserves three candidate calls, possible grouping, and review.
MAX_EXECUTION_ATTEMPTS = _env_int("MAX_EXECUTION_ATTEMPTS", 6)
MAX_MODEL_CALLS = _env_int("MAX_MODEL_CALLS", 12)
MAX_EXECUTOR_WALL_CLOCK_S = _env_float("MAX_EXECUTOR_WALL_CLOCK_S", 900.0)
MAX_SAME_TIER_RETRIES = _env_int("MAX_SAME_TIER_RETRIES", 1)

if MAX_EXECUTION_ATTEMPTS < 1:
    raise ValueError("MAX_EXECUTION_ATTEMPTS must be at least 1.")
if MAX_MODEL_CALLS < 1:
    raise ValueError("MAX_MODEL_CALLS must be at least 1.")
if SUPERVISOR_MAX_TOKENS < 1:
    raise ValueError("SUPERVISOR_MAX_TOKENS must be at least 1.")
