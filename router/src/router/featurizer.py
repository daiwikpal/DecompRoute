"""Inference-time featurizer: subtask -> the 67-d x the bandit expects.

Holds the fitted PCA + scaler and the embedding settings saved in
featurizer.npz (built by warmstart.features). Pass `embed`
(list[str] -> np.ndarray) to inject a fake; otherwise the saved
sentence-transformers model is loaded on first transform.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

META_NAMES = ["reach", "is_bottleneck", "is_terminal"]


def subtask_text(query: str, description: str) -> str:
    # Task first: bge truncates at 512 tokens and HotpotQA queries are long.
    return f"Task: {description}\nQuestion: {query}"


def make_embedder(model_name: str, revision: str | None, device: str, batch_size: int):
    """Default embedder: BAAI/bge-small-en-v1.5 via sentence-transformers."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, revision=revision, device=device)

    def embed(texts: list[str]) -> np.ndarray:
        return np.asarray(
            model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                         show_progress_bar=False),
            dtype=np.float32,
        )

    resolved = None
    try:
        from huggingface_hub import model_info

        resolved = model_info(model_name, revision=revision).sha
    except Exception:
        pass
    return embed, resolved


class Featurizer:
    """Inference-time feature builder; reproduces the training transform."""

    def __init__(self, pca_components: np.ndarray, pca_mean: np.ndarray,
                 scale_mean: np.ndarray, scale_std: np.ndarray,
                 feature_names: list[str], embed_model: str,
                 embed_revision: str | None, embed=None):
        self.pca_components = np.asarray(pca_components, dtype=np.float32)
        self.pca_mean = np.asarray(pca_mean, dtype=np.float32)
        self.scale_mean = np.asarray(scale_mean, dtype=np.float32)
        self.scale_std = np.asarray(scale_std, dtype=np.float32)
        self.feature_names = list(feature_names)
        self.embed_model = embed_model
        self.embed_revision = None if embed_revision in (None, "", "none") else embed_revision
        self._embed = embed

    @classmethod
    def load(cls, path: str | Path, embed=None) -> "Featurizer":
        z = np.load(path, allow_pickle=False)
        return cls(
            pca_components=z["pca_components"],
            pca_mean=z["pca_mean"],
            scale_mean=z["scale_mean"],
            scale_std=z["scale_std"],
            feature_names=[str(s) for s in z["feature_names"]],
            embed_model=str(z["embed_model"]),
            embed_revision=str(z["embed_revision"]),
            embed=embed,
        )

    def transform(self, query: str, subtasks: list[dict]) -> np.ndarray:
        """subtasks: list of dicts with id/description/reach/is_bottleneck/is_terminal."""
        if self._embed is None:
            self._embed, _ = make_embedder(self.embed_model, self.embed_revision,
                                           device="cpu", batch_size=64)
        texts = [subtask_text(query, st["description"]) for st in subtasks]
        emb = np.asarray(self._embed(texts), dtype=np.float32)
        return self.transform_embeddings(emb, subtasks)

    def transform_embeddings(self, emb: np.ndarray, subtasks: list[dict]) -> np.ndarray:
        z = (emb - self.pca_mean) @ self.pca_components.T
        meta = np.asarray(
            [[float(st["reach"]), float(bool(st["is_bottleneck"])),
              float(bool(st["is_terminal"]))] for st in subtasks],
            dtype=np.float32,
        )
        x = np.concatenate([z, meta], axis=1)
        return ((x - self.scale_mean) / self.scale_std).astype(np.float32)
