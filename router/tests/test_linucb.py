import numpy as np
import pytest

from warmstart.executor import TIERS
from warmstart.fit_bandit import (
    baselines,
    cost_matched,
    curve,
    oracle,
    pick_points,
    tune_reg,
)
from router import LinUCB


def toy(rng, n=60, d=4):
    X = rng.randn(n, d)
    Y = (rng.rand(n, 3) < 0.5).astype(float)
    C = rng.rand(n, 3) * np.array([0.1, 0.4, 1.0])
    return X, Y, C


def test_fit_matches_closed_form():
    rng = np.random.RandomState(0)
    X, Y, _ = toy(rng)
    reg = 3.7
    m = LinUCB(X.shape[1], reg=reg).fit(X, Y)
    Xa = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    A = reg * np.eye(X.shape[1] + 1) + Xa.T @ Xa
    for k in range(3):
        theta = np.linalg.solve(A, Xa.T @ Y[:, k])
        assert np.allclose(m.theta[k], theta)
        assert np.allclose(m.A[k], A)


def test_sequential_updates_equal_fit():
    rng = np.random.RandomState(1)
    X, Y, _ = toy(rng, n=25)
    reg = 0.5
    batch = LinUCB(X.shape[1], reg=reg).fit(X, Y)
    online = LinUCB(X.shape[1], reg=reg)
    for i in range(len(X)):
        for k in range(3):
            online.update(X[i], k, Y[i, k])
    for k in range(3):
        assert np.allclose(online.theta[k], batch.theta[k])
        assert np.allclose(online.A[k], batch.A[k])
        assert np.allclose(online.A_inv[k], np.linalg.inv(online.A[k]), atol=1e-10)


def test_select_rules():
    rng = np.random.RandomState(2)
    X, Y, _ = toy(rng, n=80)
    m = LinUCB(X.shape[1], reg=1.0, cost=np.array([0.1, 0.4, 1.0])).fit(X, Y)
    # lam=0 -> argmax predict
    assert np.array_equal(m.select(X, 0.0), np.argmax(m.predict(X), axis=1))
    # huge lam -> cheapest tier
    assert (m.select(X, 1e6) == 0).all()
    # tie -> cheaper tier: zero model, lam=0, all utilities 0
    z = LinUCB(X.shape[1], reg=1.0, cost=np.array([0.1, 0.4, 1.0]))
    assert (z.select(X[:5], 0.0) == 0).all()
    # force -> large
    force = np.zeros(len(X), dtype=bool)
    force[:10] = True
    ch = m.select(X, 0.0, force=force)
    assert (ch[:10] == TIERS.index("large")).all()


def test_ucb_bonus_larger_away_from_data():
    rng = np.random.RandomState(3)
    X, Y, _ = toy(rng, n=200)
    m = LinUCB(X.shape[1], reg=1.0, alpha=1.0).fit(X, Y)
    near = X.mean(axis=0, keepdims=True)
    far = near + 10 * np.abs(X).max()
    bonus = m.ucb(np.vstack([near, far])) - m.predict(np.vstack([near, far]))
    assert (bonus[1] > bonus[0]).all()


def test_save_load_roundtrip(tmp_path):
    rng = np.random.RandomState(4)
    X, Y, _ = toy(rng)
    m = LinUCB(X.shape[1], reg=2.0, alpha=0.5,
               cost=np.array([0.1, 0.4, 1.0])).fit(X, Y)
    m.save(tmp_path / "m.npz")
    m2 = LinUCB.load(tmp_path / "m.npz")
    assert m2.reg == m.reg and m2.alpha == m.alpha
    assert np.allclose(m2.cost, m.cost) and m2.tiers == m.tiers
    assert np.allclose(m2.predict(X), m.predict(X))
    assert np.allclose(m2.ucb(X), m.ucb(X))


def test_oracle_and_baselines():
    Y = np.array([[1, 0, 1], [0, 1, 1], [0, 0, 0], [1, 1, 0]])
    C = np.tile([0.1, 0.4, 1.0], (4, 1))
    o = oracle(Y, C, C.mean(axis=0))
    # cheapest correct: s, m, none->s(0), s ; accuracy = 3/4 have any 1
    assert o["accuracy"] == pytest.approx(0.75)
    assert o["cost"] == pytest.approx((0.1 + 0.4 + 0.1 + 0.1) / 4)
    b = baselines(Y, C, seed=0)
    assert b["always_large"]["accuracy"] == pytest.approx(Y[:, 2].mean())
    assert b["always_large"]["cost"] == pytest.approx(1.0)


def test_cost_matched():
    Y = np.tile([0, 0, 1], (10, 1))
    C = np.tile([0.1, 0.4, 1.0], (10, 1))
    r = cost_matched(Y, C, target_cost=0.55)
    assert r["p_large"] == pytest.approx(0.5)
    assert r["accuracy"] == pytest.approx(0.5)
    assert cost_matched(Y, C, target_cost=0.05) is None


def test_tune_reg_prefers_big_reg_on_noise():
    rng = np.random.RandomState(5)
    # more features than rows + pure noise -> tiny reg interpolates and loses
    Xf = rng.randn(60, 40)
    Yf = (rng.rand(60, 3) < 0.5).astype(float)  # pure noise
    Xv = rng.randn(200, 40)
    Yv = (rng.rand(200, 3) < 0.5).astype(float)
    reg, table = tune_reg(Xf, Yf, Xv, Yv, cost=np.array([0.1, 0.4, 1.0]),
                          grid=[0.01, 1.0, 1000.0])
    assert reg > 0.01
    by_reg = {r["reg"]: r["mean_brier"] for r in table}
    assert by_reg[0.01] > by_reg[reg]


def test_pick_points_on_handmade_curve():
    # accuracy peaks at lam=0.1, always-large acc 0.62, cost decreasing in lam
    rows = []
    for lam, acc, cost in [(0.0, 0.55, 0.80), (0.1, 0.63, 0.60),
                           (0.5, 0.60, 0.40), (1.0, 0.55, 0.20)]:
        rows.append({"lam": lam, "accuracy": acc, "cost": cost})
    pts = pick_points(rows, acc_large=0.62)
    assert pts["max_acc"] == 0.1
    assert pts["match_large"] == 0.1  # only lam=0.1 acc >= 0.61... 
    assert pts["half_cost"] == 0.5    # best acc among cost <= 0.5
    assert pick_points(rows, acc_large=0.70)["match_large"] is None


def test_curve_smoke():
    rng = np.random.RandomState(6)
    X, Y, C = toy(rng, n=50)
    m = LinUCB(X.shape[1], reg=1.0, cost=C.mean(axis=0)).fit(X, Y)
    rows = curve(m, X, Y, C, lams=[0.0, 1.0])
    assert len(rows) == 2
    for r in rows:
        assert 0 <= r["accuracy"] <= 1 and r["cost"] > 0
        assert abs(r["frac_small"] + r["frac_medium"] + r["frac_large"] - 1) < 1e-9
    assert rows[1]["cost"] <= rows[0]["cost"] + 1e-9
