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


# ---------------------------------------------------------------- extra node fields (v2 "allnode" variant)

TASK_TYPES = ("lookup", "extraction", "arithmetic", "reasoning", "code",
              "classification", "synthesis")
OUTPUT_TYPES = ("number", "text", "list", "boolean", "code", "label")
IMPACT_LEVELS = ("low", "high", "very_high")

# Stored in featurizer.npz["extra_spec"] as a JSON string so an inference
# Featurizer reproduces exactly these columns.
EXTRA_SPEC = (
    [{"name": f"task_type_{v}", "kind": "onehot", "field": "task_type", "value": v}
     for v in TASK_TYPES]
    + [{"name": f"output_type_{v}", "kind": "onehot", "field": "output_type", "value": v}
       for v in OUTPUT_TYPES]
    + [{"name": f"impact_level_{v}", "kind": "onehot", "field": "impact_level", "value": v}
       for v in IMPACT_LEVELS]
    + [{"name": n, "kind": "num", "field": n} for n in
       ("complexity", "dependency_impact")]
    + [{"name": n, "kind": "special"} for n in
       ("n_inputs", "n_depends_on", "depth", "n_subtasks", "prompt_chars")]
    + [{"name": "is_fallback", "kind": "special"}]
)


def _depths(subtasks: list[dict]) -> dict[str, int]:
    by_id = {s["id"]: s for s in subtasks}
    memo: dict[str, int] = {}

    def depth(sid: str, seen: frozenset = frozenset()) -> int:
        if sid in memo:
            return memo[sid]
        node = by_id.get(sid) or {}
        deps = [d for d in node.get("depends_on", []) if d in by_id and d not in seen]
        memo[sid] = 1 + max((depth(d, seen | {sid}) for d in deps), default=0)
        return memo[sid]

    return {s["id"]: depth(s["id"]) for s in subtasks}


_TYPE_PLACEHOLDER = {"number": 0, "text": "", "label": "", "code": "", "list": [], "boolean": False}


def _prompt_chars(st: dict, ctx: dict) -> float:
    """Chars of the executor prompt (query context "all") with typed placeholder
    parent results — parent outputs are unknown at routing time."""
    try:
        from execution.prompts import make_node_messages
    except ImportError:
        return 0.0
    deps = st.get("depends_on", [])
    by_id = ctx["by_id"]
    parent_outputs = {}
    for spec in st.get("inputs", []):
        pid = spec.get("from_id")
        if pid in deps:
            parent_outputs[pid] = _TYPE_PLACEHOLDER.get(spec.get("type"), "")
    for pid in deps:
        parent_outputs.setdefault(pid, "")
    resolved = [{**spec, "result": parent_outputs[spec["from_id"]]}
                for spec in st.get("inputs", []) if spec.get("from_id") in parent_outputs]
    node = {**st, "inputs": resolved, "is_terminal": bool(st.get("is_terminal")),
            "answer_format_hint": None}
    try:
        messages = make_node_messages(
            node, {p: parent_outputs[p] for p in deps},
            original_query=ctx["query"],
            parent_nodes={p: by_id.get(p, {}) for p in deps})
    except Exception:
        return 0.0
    return float(sum(len(m["content"]) for m in messages))


def _ctx(query: str, subtasks: list[dict], plan_ctx: dict | None) -> dict:
    return {
        "query": query,
        "n_subtasks": len(subtasks),
        "by_id": {s["id"]: s for s in subtasks},
        "depths": _depths(subtasks),
        "is_fallback": bool((plan_ctx or {}).get("is_fallback")),
    }


def _extra_value(st: dict, spec: dict, ctx: dict) -> float:
    kind = spec["kind"]
    if kind == "onehot":
        v = st.get(spec["field"])
        v = getattr(v, "value", v)
        return float(v == spec["value"])
    if kind == "num":
        v = st.get(spec["field"], 0)
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0
    name = spec["name"]
    if name == "n_inputs":
        return float(len(st.get("inputs", [])))
    if name == "n_depends_on":
        return float(len(st.get("depends_on", [])))
    if name == "depth":
        return float(ctx["depths"].get(st["id"], 1))
    if name == "n_subtasks":
        return float(ctx["n_subtasks"])
    if name == "prompt_chars":
        return _prompt_chars(st, ctx)
    if name == "is_fallback":
        return float(ctx["is_fallback"])
    return 0.0


def extra_matrix(subtasks: list[dict], spec: list[dict], ctx: dict) -> np.ndarray:
    return np.asarray([[_extra_value(st, s, ctx) for s in spec] for st in subtasks],
                      dtype=np.float32)


class Featurizer:
    """Inference-time feature builder; reproduces the training transform."""

    def __init__(self, pca_components: np.ndarray, pca_mean: np.ndarray,
                 scale_mean: np.ndarray, scale_std: np.ndarray,
                 feature_names: list[str], embed_model: str,
                 embed_revision: str | None, embed=None,
                 extra_spec: list[dict] | None = None):
        self.pca_components = np.asarray(pca_components, dtype=np.float32)
        self.pca_mean = np.asarray(pca_mean, dtype=np.float32)
        self.scale_mean = np.asarray(scale_mean, dtype=np.float32)
        self.scale_std = np.asarray(scale_std, dtype=np.float32)
        self.feature_names = list(feature_names)
        self.embed_model = embed_model
        self.embed_revision = None if embed_revision in (None, "", "none") else embed_revision
        self.extra_spec = extra_spec
        self._embed = embed

    @classmethod
    def load(cls, path: str | Path, embed=None) -> "Featurizer":
        import json as _json
        z = np.load(path, allow_pickle=False)
        extra = _json.loads(str(z["extra_spec"])) if "extra_spec" in z else None
        return cls(
            pca_components=z["pca_components"],
            pca_mean=z["pca_mean"],
            scale_mean=z["scale_mean"],
            scale_std=z["scale_std"],
            feature_names=[str(s) for s in z["feature_names"]],
            embed_model=str(z["embed_model"]),
            embed_revision=str(z["embed_revision"]),
            embed=embed,
            extra_spec=extra,
        )

    def transform(self, query: str, subtasks: list[dict],
                  plan_ctx: dict | None = None) -> np.ndarray:
        """subtasks: list of dicts with id/description/reach/is_bottleneck/is_terminal."""
        if self._embed is None:
            self._embed, _ = make_embedder(self.embed_model, self.embed_revision,
                                           device="cpu", batch_size=64)
        texts = [subtask_text(query, st["description"]) for st in subtasks]
        emb = np.asarray(self._embed(texts), dtype=np.float32)
        pc = dict(plan_ctx or {})
        pc.setdefault("query", query)
        return self.transform_embeddings(emb, subtasks, pc)

    def raw_features(self, emb: np.ndarray, subtasks: list[dict],
                     ctx: dict) -> np.ndarray:
        z = (emb - self.pca_mean) @ self.pca_components.T
        meta = np.asarray(
            [[float(st["reach"]), float(bool(st["is_bottleneck"])),
              float(bool(st["is_terminal"]))] for st in subtasks],
            dtype=np.float32,
        )
        parts = [z, meta]
        if self.extra_spec:
            parts.append(extra_matrix(subtasks, self.extra_spec, ctx))
        return np.concatenate(parts, axis=1)

    def transform_embeddings(self, emb: np.ndarray, subtasks: list[dict],
                             plan_ctx: dict | None = None) -> np.ndarray:
        query = (plan_ctx or {}).get("query", "")
        x = self.raw_features(emb, subtasks, _ctx(query, subtasks, plan_ctx))
        return ((x - self.scale_mean) / self.scale_std).astype(np.float32)
