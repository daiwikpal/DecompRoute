"""Model configuration and escalation thresholds."""

import math
import os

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

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "127.0.0.1:11434")
if not OLLAMA_HOST.startswith(("http://", "https://")):
    OLLAMA_HOST = f"http://{OLLAMA_HOST}"

OLLAMA_TIMEOUT_S = float(os.getenv("OLLAMA_TIMEOUT_S", "300"))

TEMPERATURE = float(os.getenv("GENERATION_TEMPERATURE", "0.0"))
MAX_TOKENS = int(os.getenv("GENERATION_MAX_TOKENS", "2048"))
NUM_CTX = int(os.getenv("GENERATION_NUM_CTX", "8192"))