import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from warmstart.executor import MODEL_BY_TIER, TIERS
from warmstart.features import (
    Featurizer,
    META_NAMES,
    build,
    params_b,
    subtask_text,
)

EMB_DIM = 16
PCA_DIM = 8


def fake_embed(texts, calls=None):
    """Deterministic embedder: a text's vector depends only on its content."""
    if calls is not None:
        calls.extend(texts)
    out = np.zeros((len(texts), EMB_DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        seed = int.from_bytes(hashlib.sha256(t.encode()).digest()[:4], "little")
        out[i] = np.random.RandomState(seed).randn(EMB_DIM)
    return out


def call(prompt, completion):
    return {"tier": "x", "model": "m", "output": "", "answer": "",
            "prompt_tokens": prompt, "completion_tokens": completion,
            "latency_s": 0, "prefill_s": 0, "decode_s": 0,
            "truncated": False, "cached": False}


def make_fixture(tmp_path: Path):
    """3 fit queries x 4 subtasks (so PCA_DIM fits), 1 val + 1 test x 2."""
    plans, swaps = [], []
    specs = [("fit", 4), ("fit", 4), ("fit", 4), ("val", 2), ("test", 2)]
    for qi, (split, n) in enumerate(specs):
        qid = f"q{qi}"
        subtasks = [
            {"id": f"s{j}", "description": f"query {qi} task {j}",
             "reach": round(0.1 * (j + 1), 1), "is_bottleneck": j % 2 == 0,
             "is_terminal": j == n - 1, "depends_on": []}
            for j in range(n)
        ]
        plans.append({"qid": qid, "source": "toy", "split": split,
                      "plan": {"query": f"question {qi}?", "subtasks": subtasks,
                               "terminal_id": f"s{n - 1}"}})
        labels, ref_calls, sw = {}, {}, {"small": {}, "medium": {}}
        for j in range(n):
            s = f"s{j}"
            labels[s] = {"small": j % 2, "medium": (j + 1) % 2, "large": 1}
            ref_calls[s] = call(10 * (qi + j + 1), 5 * (j + 1))
            sw["small"][s] = {"node_call": call(qi + j + 1, j + 1)}
            sw["medium"][s] = {"node_call": call(2 * (qi + j + 1), 2 * (j + 1))}
        swaps.append({"qid": qid, "source": "toy", "split": split,
                      "labels": labels,
                      "reference": {"calls": ref_calls}, "swaps": sw})
    sp = tmp_path / "swaps.jsonl"
    pp = tmp_path / "plans.jsonl"
    sp.write_text("".join(json.dumps(r) + "\n" for r in swaps))
    pp.write_text("".join(json.dumps(r) + "\n" for r in plans))
    return sp, pp, plans, swaps


def run_build(sp, pp, tmp_path, name="out", embed=None):
    out = tmp_path / name
    meta = build(sp, pp, out, "fake-embed", PCA_DIM, 64, "cpu",
                 embed=embed or fake_embed)
    return out, meta


def load_params(out):
    z = np.load(out / "featurizer.npz", allow_pickle=False)
    return {k: z[k] for k in ("pca_components", "pca_mean", "scale_mean", "scale_std")}


def test_shapes_and_feature_names(tmp_path):
    sp, pp, _, _ = make_fixture(tmp_path)
    out, meta = run_build(sp, pp, tmp_path)
    z = np.load(out / "features.npz", allow_pickle=False)
    n = 4 * 3 + 2 * 2
    assert z["X"].shape == (n, PCA_DIM + 3)
    assert z["Y"].shape == z["C"].shape == (n, 3)
    assert z["X"].dtype == np.float32 and z["Y"].dtype == np.int8
    names = [f"pca_{i:02d}" for i in range(PCA_DIM)] + META_NAMES
    assert meta["feature_names"] == names
    fz = np.load(out / "featurizer.npz", allow_pickle=False)
    assert [str(s) for s in fz["feature_names"]] == names


def test_pca_and_scaler_fit_on_fit_split_only(tmp_path):
    sp, pp, plans, _ = make_fixture(tmp_path)
    out1, _ = run_build(sp, pp, tmp_path, "a")
    # Perturb every val/test subtask description, rebuild, params unchanged.
    for rec in plans:
        if rec["split"] != "fit":
            for st in rec["plan"]["subtasks"]:
                st["description"] += " PERTURBED"
    pp.write_text("".join(json.dumps(r) + "\n" for r in plans))
    out2, _ = run_build(sp, pp, tmp_path, "b")
    p1, p2 = load_params(out1), load_params(out2)
    for k in p1:
        assert np.array_equal(p1[k], p2[k]), k


def test_fit_split_standardized(tmp_path):
    sp, pp, _, _ = make_fixture(tmp_path)
    out, _ = run_build(sp, pp, tmp_path)
    z = np.load(out / "features.npz", allow_pickle=False)
    fit = z["split"] == "fit"
    assert np.allclose(z["X"][fit].mean(axis=0), 0, atol=1e-5)
    assert np.allclose(z["X"][fit].std(axis=0), 1, atol=1e-5)


def test_cost_and_labels(tmp_path):
    sp, pp, plans, swaps = make_fixture(tmp_path)
    out, meta = run_build(sp, pp, tmp_path)
    z = np.load(out / "features.npz", allow_pickle=False)
    params = {t: params_b(MODEL_BY_TIER[t]) for t in TIERS}
    # Hand-computed expected raw costs.
    expected_raw = []
    for rec, sw in zip(plans, swaps):
        for st in rec["plan"]["subtasks"]:
            row = []
            for tier in TIERS:
                c = (sw["reference"]["calls"][st["id"]] if tier == "large"
                     else sw["swaps"][tier][st["id"]]["node_call"])
                row.append(params[tier] * (c["prompt_tokens"] + c["completion_tokens"]))
            expected_raw.append(row)
    raw = np.asarray(expected_raw)
    fit = np.array([r["split"] == "fit" for r in plans for _ in r["plan"]["subtasks"]])
    norm = raw[fit, TIERS.index("large")].mean()
    assert np.allclose(z["C"], raw / norm, rtol=1e-5)
    assert np.isclose(z["C"][fit, TIERS.index("large")].mean(), 1.0)
    assert meta["cost_normalizer"] == pytest.approx(norm)
    # Y matches labels dict and rows align with qid/sid.
    by_qid = {s["qid"]: s for s in swaps}
    for i in range(len(z["qid"])):
        labels = by_qid[str(z["qid"][i])]["labels"][str(z["sid"][i])]
        assert list(z["Y"][i]) == [labels[t] for t in TIERS]


def test_text_task_before_question(tmp_path):
    sp, pp, _, _ = make_fixture(tmp_path)
    calls = []
    run_build(sp, pp, tmp_path, embed=lambda t: fake_embed(t, calls))
    assert calls == [f"Task: {c.split('Task: ')[1]}" for c in calls]
    for c in calls:
        assert c.startswith("Task: ") and "\nQuestion: " in c


def test_featurizer_reproduces_training_rows(tmp_path):
    sp, pp, plans, _ = make_fixture(tmp_path)
    out, _ = run_build(sp, pp, tmp_path)
    z = np.load(out / "features.npz", allow_pickle=False)
    fz = Featurizer.load(out / "featurizer.npz", embed=fake_embed)
    i = 0
    for rec in plans:
        x = fz.transform(rec["plan"]["query"], rec["plan"]["subtasks"])
        n = len(rec["plan"]["subtasks"])
        assert np.array_equal(x, z["X"][i:i + n])
        i += n


def test_params_b_parsing():
    assert params_b("qwen3:4b-q4_K_M") == 4.0
    assert params_b("qwen3:14b-q4_K_M") == 14.0
    assert params_b("qwen3:32b-q4_K_M") == 32.0
    assert params_b("model-1.5B-it") == 1.5
    with pytest.raises(ValueError):
        params_b("qwen3-no-size")


def test_subtask_text_order():
    t = subtask_text("the query", "do the thing")
    assert t == "Task: do the thing\nQuestion: the query"
