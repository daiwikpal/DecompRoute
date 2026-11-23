"""Allow policy/unit tests to run without a local Ollama installation."""

from __future__ import annotations

import sys
import types


if "ollama" not in sys.modules:
    try:
        import ollama  # noqa: F401
    except ImportError:
        stub = types.ModuleType("ollama")

        class _UnusedClient:
            def __init__(self, *args, **kwargs):
                pass

            def chat(self, *args, **kwargs):
                raise RuntimeError("Ollama is not available in unit tests.")

        stub.Client = _UnusedClient
        sys.modules["ollama"] = stub
