"""Tier names and the model served on each tier.

MODEL_BY_TIER values can be overridden with OLLAMA_{SMALL,MEDIUM,LARGE}_MODEL.
"""
import os

MODEL_BY_TIER = {
    "small": os.getenv("OLLAMA_SMALL_MODEL", "qwen3:4b-q4_K_M"),
    "medium": os.getenv("OLLAMA_MEDIUM_MODEL", "qwen3:14b-q4_K_M"),
    "large": os.getenv("OLLAMA_LARGE_MODEL", "qwen3:32b-q4_K_M"),
}
TIERS = ("small", "medium", "large")  # cheapest first
