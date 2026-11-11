import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from decomposer.dag import build_plan, single_node_plan
from decomposer.schema import PlanDraft, SubtaskDraft

from warmstart.executor import MODEL_BY_TIER, TIERS
from router import LinUCB, Router

EMB_DIM = 4
PCA_DIM = 2
N_FEAT = PCA_DIM + 3


def fake_embed(texts):
    out = np.zeros((len(texts), EMB_DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        seed = int.from_bytes(hashlib.sha256(t.encode()).digest()[:4], "little")
        out[i] = np.random.RandomState(seed).randn(EMB_DIM)
    return out


def make_artifacts(tmp_path):
    fd = tmp_path / "features"
    bd = tmp_path / "bandit"
    fd.mkdir()
    bd.mkdir()
    rng = np.random.RandomState(0)
    np.savez(fd / "featurizer.npz",
             pca_components=rng.randn(PCA_DIM, EMB_DIM).astype(np.float32),
             pca_mean=np.zeros(EMB_DIM, dtype=np.float32),
             scale_mean=np.zeros(N_FEAT, dtype=np.float32),
             scale_std=np.ones(N_FEAT, dtype=np.float32),
             feature_names=np.array([f"pca_{i:02d}" for i in range(PCA_DIM)]
                                    + ["reach", "is_bottleneck", "is_terminal"]),
             embed_model=np.array("fake"), embed_revision=np.array("none"))
    bandit = LinUCB(N_FEAT, reg=1.0, cost=np.array([0.1, 0.4, 1.0]))
    Xf = rng.randn(50, N_FEAT)
    Yf = (rng.rand(50, 3) < [0.8, 0.5, 0.6]).astype(float)
    bandit.fit(Xf, Yf)
    bandit.save(bd / "linucb.npz")
    (bd / "results.json").write_text(json.dumps(
        {"operating_points": {"full": {"max_acc": {"lam": 0.25}}}}))
    return bd, fd


def make_plan(query="What is 6 times 7?"):
    draft = PlanDraft(subtasks=[
        SubtaskDraft(id="s1", description="compute 6 times 7", task_type="arithmetic",
                     output_name="prod", output_type="number", depends_on=[], complexity=1),
        SubtaskDraft(id="s2", description="report {prod}", task_type="reasoning",
                     output_name="final", output_type="text", depends_on=["s1"], complexity=1),
    ])
    return build_plan(query, draft)


@pytest.fixture
def router(tmp_path):
    bd, fd = make_artifacts(tmp_path)
    return Router.load(bd, fd, embed=fake_embed)


def test_route_returns_decisions(router):
    plan = make_plan()
    ds = router.route_plan(plan)
    assert list(ds) == [s.id for s in plan.subtasks]
    for sid, d in ds.items():
        assert d.tier in TIERS and d.model == MODEL_BY_TIER[d.tier]
        assert set(d.p) == set(TIERS) and set(d.utility) == set(TIERS)
        assert d.x.shape == (N_FEAT,)
        assert "x" not in d.to_dict()


def test_plan_forms_give_identical_decisions(router):
    plan = make_plan()
    d_obj = router.route_plan(plan)
    d_dict = router.route_plan(plan.model_dump(mode="json"))
    d_row = router.route_plan({"qid": "q1", "plan": plan.model_dump(mode="json")})
    for sid in d_obj:
        assert d_obj[sid].tier == d_dict[sid].tier == d_row[sid].tier
        assert np.array_equal(d_obj[sid].x, d_dict[sid].x)


def test_route_subtask_matches_route_plan(router):
    plan = make_plan()
    ds = router.route_plan(plan)
    for st in plan.subtasks:  # decomposer Subtask form
        d = router.route_subtask(plan.query, st)
        ref = ds[st.id]
        assert d.tier == ref.tier and d.forced == ref.forced
        assert d.p == pytest.approx(ref.p) and d.utility == pytest.approx(ref.utility)
        assert np.allclose(d.x, ref.x)
    for st in plan.model_dump(mode="json")["subtasks"]:  # dict form
        d = router.route_subtask(plan.query, st)
        assert d.tier == ds[st["id"]].tier
        assert np.allclose(d.x, ds[st["id"]].x)


def test_route_subtask_missing_fields(router):
    bare = {"id": "s1", "description": "do it", "depends_on": []}
    with pytest.raises(ValueError, match="route_plan"):
        router.route_subtask("q?", bare)
    with pytest.raises(ValueError, match="reach"):
        router.route_subtask("q?", {**bare, "is_terminal": True})
    ok = {**bare, "reach": 1.0, "is_bottleneck": True, "is_terminal": True}
    assert router.route_subtask("q?", ok).tier in TIERS


def test_route_subtask_force_large(tmp_path):
    bd, fd = make_artifacts(tmp_path)
    sub = {"id": "s9", "description": "do it", "depends_on": [],
           "reach": 1.0, "is_bottleneck": True, "is_terminal": True}
    r = Router.load(bd, fd, embed=fake_embed, force_large={"terminal"})
    d = r.route_subtask("q?", sub)
    assert d.forced and d.tier == "large"
    d2 = r.route_subtask("q?", {**sub, "is_terminal": False, "depends_on": ["s1"]})
    assert not d2.forced
    r2 = Router.load(bd, fd, embed=fake_embed, force_large={"first"})
    assert r2.route_subtask("q?", {**sub, "is_terminal": False}).forced


def test_force_large(tmp_path):
    bd, fd = make_artifacts(tmp_path)
    for forced, expect in [({"terminal"}, {"s2"}), ({"first"}, {"s1"}),
                           ({"terminal", "first"}, {"s1", "s2"})]:
        r = Router.load(bd, fd, embed=fake_embed, force_large=forced)
        ds = r.route_plan(make_plan())
        for sid, d in ds.items():
            assert d.forced == (sid in expect)
            if d.forced:
                assert d.tier == "large"
    with pytest.raises(ValueError):
        Router.load(bd, fd, embed=fake_embed, force_large={"bogus"})


def test_huge_lam_and_select_agreement(router):
    plan = make_plan()
    ds = Router(router.bandit, router.featurizer, lam=1e6).route_plan(plan)
    assert all(d.tier == "small" for d in ds.values())
    ds = router.route_plan(plan)
    X = np.stack([d.x for d in ds.values()])
    expected = router.bandit.select(X, router.lam)
    assert [TIERS[i] for i in expected] == [d.tier for d in ds.values()]
    assert router(plan) == {sid: d.tier for sid, d in ds.items()}


def test_update_touches_only_chosen_arm(router):
    ds = router.route_plan(make_plan())
    A0, b0 = router.bandit.A.copy(), router.bandit.b.copy()
    router.update(ds, {"s1": 1.0, "ghost": 0.0})
    d = ds["s1"]
    k = TIERS.index(d.tier)
    xa = np.concatenate([d.x, [1.0]])
    for j in range(3):
        if j == k:
            assert np.allclose(router.bandit.A[j], A0[j] + np.outer(xa, xa))
            assert np.allclose(router.bandit.b[j], b0[j] + xa)
        else:
            assert np.array_equal(router.bandit.A[j], A0[j])
            assert np.array_equal(router.bandit.b[j], b0[j])


def test_load_lam_default_and_missing(tmp_path):
    bd, fd = make_artifacts(tmp_path)
    r = Router.load(bd, fd, embed=fake_embed)
    assert r.lam == 0.25
    (bd / "results.json").write_text(json.dumps({"operating_points": {}}))
    with pytest.raises(ValueError, match="lam"):
        Router.load(bd, fd, embed=fake_embed)
    r = Router.load(bd, fd, embed=fake_embed, lam=0.5, alpha=0.7)
    assert r.lam == 0.5 and r.bandit.alpha == 0.7


def test_single_node_plan_routes(router):
    ds = router.route_plan(single_node_plan("What is 6 times 7?"))
    assert list(ds) == ["s1"] and ds["s1"].tier in TIERS


def test_package_exports_and_no_warmstart_dependency():
    import router

    for name in ("Router", "Decision", "LinUCB", "Featurizer", "TIERS", "MODEL_BY_TIER"):
        assert hasattr(router, name), name
    out = subprocess.run(
        [sys.executable, "-c",
         "import router, sys; "
         "bad=[m for m in sys.modules if m.split('.')[0]=='warmstart']; "
         "assert not bad, bad"],
        capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
