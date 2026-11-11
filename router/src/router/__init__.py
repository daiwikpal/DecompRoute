"""Public router package: plan or subtask in, model-tier assignment out.

  from router import Router
  router = Router.load()
  assign = router(plan)              # {sid: "small" | "medium" | "large"}
"""
from .featurizer import META_NAMES, Featurizer, make_embedder, subtask_text
from .linucb import LinUCB
from .routing import Decision, Router
from .tiers import MODEL_BY_TIER, TIERS

__all__ = [
    "Router",
    "Decision",
    "LinUCB",
    "Featurizer",
    "TIERS",
    "MODEL_BY_TIER",
    "META_NAMES",
    "subtask_text",
    "make_embedder",
]
