"""Offline comparison of router model variants (ideas 2 and 5).

Every variant outputs a score per tier and uses the same rule as the deployed
router: pick argmax_k score_k - lam * cost_k, cost_k = fit-split mean cost.
Hyperparameters are tuned on val (log-loss / Brier), lam is picked on val, and
test is touched only for reporting.

Variants
  ridge          current router: one ridge per tier on X (67 feats)
  ridge+plan     same, X plus planner/plan-shape features (idea 5)
  gbdt+plan      gradient-boosted trees per tier on X plus plan feats (idea 5)
  gap            idea 2: score_k = P(k and small differ) * (2 P(k wins | differ) - 1)
                 for k in {medium, large}, score_small = 0; logistic regressions
  gap gbdt+plan  idea 2 + 5: the same gap model with GBDT on X plus plan feats
A ridge fit on (Y_k - Y_small) would equal the ridge difference exactly, so the
gap idea is tested with a non-linear (hurdle) form instead.

Two operating points per variant: max val accuracy, and cost-matched (val cost
closest to the ridge baseline's max-acc val cost). Test good/bad calls count
subtasks where the tiers disagree and the chosen tier was right/wrong. 95% CIs
come from a paired bootstrap over test questions (difference vs ridge).

Usage (from router/): python -m warmstart.compare_models
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from router.linucb import LinUCB

from .decompose_pool import file_sha256, git_commit, read_jsonl
from .executor import TIERS
from .fit_bandit import LAMS, REG_GRID, mean_brier

TASK_TYPES = ["arithmetic", "classification", "extraction", "lookup", "reasoning", "synthesis", "code"]
OUTPUT_TYPES = ["number", "text", "label", "list", "boolean", "code"]
PLAN_NAMES = ([f"task_type={t}" for t in TASK_TYPES] + [f"output_type={t}" for t in OUTPUT_TYPES]
              + ["complexity", "n_inputs", "n_depends_on", "depth", "n_subtasks", "log_prompt_tokens"])
GBDT_GRID = [dict(max_depth=d, learning_rate=lr, max_iter=it, l2_regularization=l2)
             for d, lr, it, l2 in itertools.product([2, 3, 4], [0.03, 0.1], [100, 300], [0.0, 1.0])]
LOGREG_C = [0.001, 0.01, 0.1, 1.0, 10.0]


def plan_features(plans_path: Path, qid, sid, prompt_tokens_large) -> np.ndarray:
    """Planner fields and plan shape, all known before the subtask runs."""
    rows = {}
    for rec in read_jsonl(plans_path):
        sts = rec["plan"]["subtasks"]
        deps = {s["id"]: s.get("depends_on") or [] for s in sts}
        depth = {}

        def d(i):
            if i not in depth:
                depth[i] = 1 + max((d(j) for j in deps[i] if j in deps), default=-1)
            return depth[i]

        for s in sts:
            rows[rec["qid"], s["id"]] = (
                [float(s.get("task_type") == t) for t in TASK_TYPES]
                + [float(s.get("output_type") == t) for t in OUTPUT_TYPES]
                + [float(s.get("complexity") or 0), float(len(s.get("inputs") or [])),
                   float(len(deps[s["id"]])), float(d(s["id"])), float(len(sts))])
    F = np.array([rows[str(q), str(s)] for q, s in zip(qid, sid)])
    return np.concatenate([F, np.log1p(prompt_tokens_large)[:, None]], axis=1)


def standardize(F, fit):
    mu, sd = F[fit].mean(0), F[fit].std(0)
    return (F - mu) / np.where(sd > 0, sd, 1.0)


def fit_ridge(X, Y, fit, val, cost):
    best = min(REG_GRID, key=lambda r: mean_brier(
        LinUCB(X.shape[1], reg=r, cost=cost).fit(X[fit], Y[fit]), X[val], Y[val]))
    m = LinUCB(X.shape[1], reg=best, cost=cost).fit(X[fit], Y[fit])
    return m.predict(X), {"reg": best}


def _clf(kind, params):
    if kind == "logreg":
        return LogisticRegression(C=params, max_iter=2000)
    return HistGradientBoostingClassifier(random_state=0, early_stopping=False, **params)


def fit_binary(kind, X, y, fit_rows, val_rows):
    """Tune on val log-loss, return P(y=1) for every row and the chosen params."""
    grid = LOGREG_C if kind == "logreg" else GBDT_GRID
    best = min(grid, key=lambda p: log_loss(
        y[val_rows], _clf(kind, p).fit(X[fit_rows], y[fit_rows]).predict_proba(X[val_rows])[:, 1],
        labels=[0, 1]))
    return _clf(kind, best).fit(X[fit_rows], y[fit_rows]).predict_proba(X)[:, 1], best


def fit_per_tier(kind, X, Y, fit, val):
    cols, params = zip(*(fit_binary(kind, X, Y[:, k], fit, val) for k in range(len(TIERS))))
    return np.stack(cols, 1), {TIERS[k]: params[k] for k in range(len(TIERS))}


def fit_gap(kind, X, Y, fit, val):
    """score_small = 0; score_k = P(differ) * (2 P(k wins | differ) - 1)."""
    S, params = np.zeros(Y.shape), {}
    for k in range(1, len(TIERS)):
        differ = (Y[:, k] != Y[:, 0]).astype(int)
        wins = (Y[:, k] > Y[:, 0]).astype(int)
        p_d, pd_par = fit_binary(kind, X, differ, fit, val)
        p_w, pw_par = fit_binary(kind, X, wins, fit & (differ == 1), val & (differ == 1))
        S[:, k] = p_d * (2 * p_w - 1)
        params[TIERS[k]] = {"differ": pd_par, "wins_given_differ": pw_par}
    return S, params


def choose(S, lam, cost):
    u = S - lam * cost[None, :]
    return np.argmax(u >= u.max(1, keepdims=True) - 1e-12, axis=1)  # ties -> cheaper tier


def evaluate(ch, Y, C, rows):
    Yr, Cr, cr = Y[rows], C[rows], ch[rows]
    i = np.arange(len(cr))
    got, disagree = Yr[i, cr], Yr.min(1) != Yr.max(1)
    return {"accuracy": float(got.mean()), "cost": float(Cr[i, cr].mean()),
            **{f"frac_{t}": float((cr == k).mean()) for k, t in enumerate(TIERS)},
            "good": int((disagree & (got == 1)).sum()), "bad": int((disagree & (got == 0)).sum()),
            "agree": int((~disagree).sum())}


def bootstrap_diff(ch, ch_base, Y, rows, qid, n_boot=2000, seed=0):
    """Paired bootstrap over test questions: accuracy and good-call-rate deltas vs base."""
    Yr, q = Y[rows], qid[rows]
    i = np.arange(len(Yr))
    g, gb = Yr[i, ch[rows]], Yr[i, ch_base[rows]]
    dis = Yr.min(1) != Yr.max(1)
    uq, inv = np.unique(q, return_inverse=True)
    per = lambda v: np.bincount(inv, weights=v, minlength=len(uq))
    n_q, acc_d, dis_q, good_q, good_bq = per(np.ones(len(g))), per(g - gb), per(dis), per(dis * g), per(dis * gb)
    rng = np.random.RandomState(seed)
    da, dr = [], []
    for _ in range(n_boot):
        b = rng.randint(0, len(uq), len(uq))
        da.append(acc_d[b].sum() / n_q[b].sum())
        dr.append((good_q[b].sum() - good_bq[b].sum()) / dis_q[b].sum())
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"acc_delta": float(acc_d.sum() / n_q.sum()), "acc_delta_ci": ci(da),
            "good_rate_delta": float((good_q.sum() - good_bq.sum()) / dis_q.sum()),
            "good_rate_delta_ci": ci(dr)}


def run(features_path: Path, plans_path: Path, out: Path) -> dict:
    z = np.load(features_path, allow_pickle=False)
    X, Y, C = z["X"].astype(np.float64), z["Y"].astype(int), z["C"].astype(np.float64)
    qid, sid, split = z["qid"].astype(str), z["sid"].astype(str), z["split"].astype(str)
    fit, val, test = (split == s for s in ("fit", "val", "test"))
    cost = C[fit].mean(0)
    Xp = np.concatenate([X, standardize(plan_features(plans_path, qid, sid,
                                                      z["prompt_tokens"][:, 2]), fit)], axis=1)

    scores, params = {}, {}
    scores["ridge"], params["ridge"] = fit_ridge(X, Y, fit, val, cost)
    scores["ridge+plan"], params["ridge+plan"] = fit_ridge(Xp, Y, fit, val, cost)
    scores["gbdt+plan"], params["gbdt+plan"] = fit_per_tier("gbdt", Xp, Y, fit, val)
    scores["gap"], params["gap"] = fit_gap("logreg", X, Y, fit, val)
    scores["gap gbdt+plan"], params["gap gbdt+plan"] = fit_gap("gbdt", Xp, Y, fit, val)

    curves, picks = {}, {}
    for name, S in scores.items():
        rows = [{"lam": float(l), "val": evaluate(choose(S, l, cost), Y, C, val),
                 "test": evaluate(choose(S, l, cost), Y, C, test)} for l in LAMS]
        curves[name] = rows
        va = np.array([r["val"]["accuracy"] for r in rows])
        picks[name] = {"max_acc": float(LAMS[np.where(va == va.max())[0][-1]])}
    base_cost = next(r["val"]["cost"] for r in curves["ridge"] if r["lam"] == picks["ridge"]["max_acc"])
    for name, rows in curves.items():
        vc = np.array([r["val"]["cost"] for r in rows])
        picks[name]["cost_matched"] = float(LAMS[int(np.argmin(np.abs(vc - base_cost)))])

    results = {"inputs": {"features": {"path": str(features_path), "sha256": file_sha256(features_path)},
                          "plans": str(plans_path)},
               "git_commit": git_commit(), "cost_tiers": cost.tolist(), "tiers": list(TIERS),
               "plan_feature_names": PLAN_NAMES, "params": params, "models": {}}
    for name, S in scores.items():
        results["models"][name] = {}
        for point, lam in picks[name].items():
            base_lam = picks["ridge"][point]
            ch, ch_b = choose(S, lam, cost), choose(scores["ridge"], base_lam, cost)
            results["models"][name][point] = {
                "lam": lam, "val": evaluate(ch, Y, C, val), "test": evaluate(ch, Y, C, test),
                "vs_ridge_test": bootstrap_diff(ch, ch_b, Y, test, qid)}
        results["models"][name]["curve"] = [{"lam": r["lam"], **{f"{s}_{k}": r[s][k] for s in ("val", "test")
                                             for k in ("accuracy", "cost")}} for r in curves[name]]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=Path("data/features/features.npz"))
    ap.add_argument("--plans", type=Path, default=Path("data/plans.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/bandit/compare.json"))
    args = ap.parse_args(argv)
    res = run(args.features, args.plans, args.out)
    for name, m in res["models"].items():
        for point in ("max_acc", "cost_matched"):
            t, d = m[point]["test"], m[point]["vs_ridge_test"]
            print(f"{name:14s} {point:12s} lam={m[point]['lam']:.3f} acc {t['accuracy']:.3f} "
                  f"cost {t['cost']:.3f} s/m/l {t['frac_small']:.2f}/{t['frac_medium']:.2f}/{t['frac_large']:.2f} "
                  f"good {t['good']} bad {t['bad']}  dacc {d['acc_delta']:+.3f} {d['acc_delta_ci']} "
                  f"dgood {d['good_rate_delta']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
