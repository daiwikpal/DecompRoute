"""Router step 1: build the subtask feature matrix from plans + swap runs.

One row per (qid, subtask id), in plans.jsonl order then subtask order.
x = [PCA-64 of a bge-small-en-v1.5 embedding of
     f"Task: {description}\\nQuestion: {query}",            # Task first: bge
     reach, is_bottleneck, is_terminal]                     # truncates at 512
standardized with mean/std fit on the fit split only (PCA also fit-split
only). y = labels[sid][tier] (int8, TIERS order). cost[i,k] =
params_B[k] * (prompt_tokens + completion_tokens) of tier k's call for that
subtask (large: reference.calls; small/medium: swaps[tier][sid].node_call),
normalized so the mean large cost over the fit split is 1.0.

Outputs in --out:
  features.npz       X float32 Nx67, Y int8 Nx3, C float32 Nx3,
                     prompt_tokens/completion_tokens int32 Nx3, and the
                     string arrays qid, sid, split, source.
  featurizer.npz     PCA components/mean, scaler mean/std, feature names,
                     embed model name/revision -> Featurizer.load() gives the
                     identical transform for inference.
  features.meta.json feature names, tiers, params_B, cost normalizer, PCA
                     explained variance, split counts, input hashes, commit.

Usage (from router/):
  python -m warmstart.features                      # writes data/features/
  python -m warmstart.features --device cuda --batch-size 256
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from .decompose_pool import file_sha256, git_commit, read_jsonl
from .executor import MODEL_BY_TIER, TIERS

META_NAMES = ["reach", "is_bottleneck", "is_terminal"]


def params_b(model: str) -> float:
    """Parameter count in billions from a model name like 'qwen3:14b-q4_K_M'."""
    m = re.search(r"(\d+(?:\.\d+)?)b", model.lower())
    if not m:
        raise ValueError(f"cannot parse parameter size from model name {model!r}")
    return float(m.group(1))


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


def iter_rows(swaps: dict[str, dict], plans: list[dict]):
    """Yield (plan, swaps_record, subtask) in a deterministic order."""
    for rec in plans:
        qid = rec["qid"]
        sw = swaps.get(qid)
        if sw is None:
            raise KeyError(f"qid {qid!r} has a plan but no swaps record")
        for st in rec["plan"]["subtasks"]:
            yield rec, sw, st


def tier_call(sw: dict, sid: str, tier: str) -> dict:
    if tier == "large":
        return sw["reference"]["calls"][sid]
    return sw["swaps"][tier][sid]["node_call"]


class Featurizer:
    """Inference-time feature builder; reproduces the training transform.

    Holds the fitted PCA + scaler and the embedding settings saved in
    featurizer.npz. Pass `embed` (list[str] -> np.ndarray) to inject a fake;
    otherwise the saved sentence-transformers model is loaded.
    """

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


def build(swaps_path: Path, plans_path: Path, out_dir: Path, model_name: str,
          pca_dim: int, batch_size: int, device: str,
          embed=None, embed_revision: str | None = None) -> dict:
    from sklearn.decomposition import PCA

    t0 = time.time()
    plans = read_jsonl(plans_path)
    swaps = {r["qid"]: r for r in read_jsonl(swaps_path)}

    rows = list(iter_rows(swaps, plans))
    qid = np.array([r["qid"] for r, _, _ in rows])
    sid = np.array([st["id"] for _, _, st in rows])
    source = np.array([r["source"] for r, _, _ in rows])
    split = np.array([r["split"] for r, _, _ in rows])
    fit_mask = split == "fit"

    if embed is None:
        embed, resolved_revision = make_embedder(model_name, embed_revision, device, batch_size)
    else:
        resolved_revision = embed_revision
    texts = [subtask_text(r["plan"]["query"], st["description"]) for r, _, st in rows]
    emb = np.asarray(embed(texts), dtype=np.float32)

    pca = PCA(n_components=pca_dim, random_state=0)
    pca.fit(emb[fit_mask])
    # Same float32 ops as Featurizer.transform_embeddings so rows are bit-equal.
    pca_components = pca.components_.astype(np.float32)
    pca_mean = pca.mean_.astype(np.float32)
    z = (emb - pca_mean) @ pca_components.T

    meta = np.asarray(
        [[float(st["reach"]), float(bool(st["is_bottleneck"])),
          float(bool(st["is_terminal"]))] for _, _, st in rows],
        dtype=np.float32,
    )
    x_raw = np.concatenate([z, meta], axis=1)
    scale_mean = x_raw[fit_mask].mean(axis=0)
    scale_std = x_raw[fit_mask].std(axis=0)
    scale_std = np.where(scale_std == 0, 1.0, scale_std)
    X = ((x_raw - scale_mean) / scale_std).astype(np.float32)

    params = {t: params_b(MODEL_BY_TIER[t]) for t in TIERS}
    Y = np.zeros((len(rows), len(TIERS)), dtype=np.int8)
    C = np.zeros((len(rows), len(TIERS)), dtype=np.float64)
    ptoks = np.zeros((len(rows), len(TIERS)), dtype=np.int32)
    ctoks = np.zeros((len(rows), len(TIERS)), dtype=np.int32)
    for i, (_, sw, st) in enumerate(rows):
        labels = sw["labels"][st["id"]]
        for k, tier in enumerate(TIERS):
            Y[i, k] = labels[tier]
            call = tier_call(sw, st["id"], tier)
            pt, ct = int(call["prompt_tokens"]), int(call["completion_tokens"])
            ptoks[i, k], ctoks[i, k] = pt, ct
            C[i, k] = params[tier] * (pt + ct)
    cost_norm = float(C[fit_mask, TIERS.index("large")].mean())
    C = (C / cost_norm).astype(np.float32)

    n_pca = pca_dim
    feature_names = [f"pca_{i:02d}" for i in range(n_pca)] + META_NAMES

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "features.npz",
        X=X, Y=Y, C=C, prompt_tokens=ptoks, completion_tokens=ctoks,
        qid=qid, sid=sid, split=split, source=source,
    )
    np.savez_compressed(
        out_dir / "featurizer.npz",
        pca_components=pca_components,
        pca_mean=pca_mean,
        scale_mean=scale_mean.astype(np.float32),
        scale_std=scale_std.astype(np.float32),
        feature_names=np.array(feature_names),
        embed_model=np.array(model_name),
        embed_revision=np.array(resolved_revision or "none"),
    )
    meta_out = {
        "feature_names": feature_names,
        "tiers": list(TIERS),
        "params_B": params,
        "cost_normalizer": cost_norm,
        "pca": {
            "n_components": n_pca,
            "explained_variance_total": float(pca.explained_variance_ratio_.sum()),
            "explained_variance_first8": [float(v) for v in pca.explained_variance_ratio_[:8]],
        },
        "embed_model": model_name,
        "embed_revision": resolved_revision,
        "n_rows": int(len(rows)),
        "split_counts": {s: int((split == s).sum()) for s in sorted(set(split.tolist()))},
        "inputs": {
            "swaps": {"path": str(swaps_path), "sha256": file_sha256(swaps_path)},
            "plans": {"path": str(plans_path), "sha256": file_sha256(plans_path)},
        },
        "git_commit": git_commit(),
        "runtime_s": round(time.time() - t0, 1),
    }
    (out_dir / "features.meta.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    return meta_out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--swaps", type=Path, default=Path("data/swaps.jsonl"))
    ap.add_argument("--plans", type=Path, default=Path("data/plans.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/features"))
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--revision", default=None, help="HF revision override")
    ap.add_argument("--pca-dim", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    meta = build(args.swaps, args.plans, args.out, args.model, args.pca_dim,
                 args.batch_size, args.device, embed_revision=args.revision)
    print(json.dumps({"n_rows": meta["n_rows"], "split_counts": meta["split_counts"],
                      "pca_explained_variance_total": meta["pca"]["explained_variance_total"],
                      "cost_normalizer": meta["cost_normalizer"],
                      "embed_revision": meta["embed_revision"],
                      "runtime_s": meta["runtime_s"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
