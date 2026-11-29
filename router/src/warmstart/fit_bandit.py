"""Router step 2: tune the LinUCB warm start and evaluate it offline.

Fits one ridge per tier on the fit split (every arm sees every row — the swap
labels give full information), tunes `reg` on val Brier score, sweeps the
cost penalty lambda, picks operating points on val only, and reports val/test
accuracy and realized cost. NOTE: "accuracy" here is a per-subtask
single-swap estimate — the label assumes every *other* subtask runs on large —
not end-to-end pipeline accuracy.

Ablations (each tunes its own reg): prior (intercept only), meta (cols 64:67),
embed (cols :64), full (all 67). Baselines: always-<tier>, uniform-random,
cost-matched random (large w.p. p else small, p set so expected cost matches
the router's), and the oracle (cheapest tier with label 1). Also evaluates a
"forced" variant where terminal and first (no depends_on) subtasks are pinned
to large, per the deployment default.

Outputs in --out: linucb.npz (full model, tuned reg, fit split only),
curve.csv (model, split, lam, accuracy, cost, frac_<tier>), results.json
(reg tables, Brier/AUC, operating points, baselines, input hash, commit).

Usage (from router/):
  python -m warmstart.fit_bandit
  python -m warmstart.fit_bandit --features data/features/features.npz --out data/bandit
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .decompose_pool import file_sha256, git_commit, read_jsonl
from .executor import TIERS
from router.linucb import LinUCB

REG_GRID = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
LAMS = [0.0] + list(np.geomspace(1e-3, 1.0, 60))
ABLATIONS = {
    "prior": lambda X: X[:, :0],
    "meta": lambda X: X[:, 64:67],
    "embed": lambda X: X[:, :64],
    "full": lambda X: X,
}


def brier(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.clip(pred, 0.0, 1.0) - y) ** 2))


def auc(pred: np.ndarray, y: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, pred))


def arm_metrics(model: LinUCB, X: np.ndarray, Y: np.ndarray) -> dict:
    pred = model.predict(X)
    return {TIERS[k]: {"brier": brier(pred[:, k], Y[:, k]),
                       "auc": auc(pred[:, k], Y[:, k])}
            for k in range(len(TIERS))}


def mean_brier(model: LinUCB, X: np.ndarray, Y: np.ndarray) -> float:
    pred = model.predict(X)
    return float(np.mean([brier(pred[:, k], Y[:, k]) for k in range(len(TIERS))]))


def tune_reg(X_fit, Y_fit, X_val, Y_val, cost, grid=REG_GRID):
    """Pick the reg minimizing mean val Brier across the 3 arms."""
    table = []
    best = None
    for reg in grid:
        m = LinUCB(X_fit.shape[1], reg=reg, cost=cost).fit(X_fit, Y_fit)
        row = {"reg": reg, "mean_brier": mean_brier(m, X_val, Y_val),
               "arms": arm_metrics(m, X_val, Y_val)}
        table.append(row)
        if best is None or row["mean_brier"] < best["mean_brier"]:
            best = row
    return best["reg"], table


def curve(model: LinUCB, X, Y, C, lams=LAMS, force=None) -> list[dict]:
    """Per-lam accuracy (mean Y[i, chosen]) and realized cost (mean C[i, chosen])."""
    n, rows = len(X), []
    for lam in lams:
        ch = model.select(X, lam, force=force)
        cnt = np.bincount(ch, minlength=len(TIERS))
        rows.append({"lam": float(lam),
                     "accuracy": float(Y[np.arange(n), ch].mean()),
                     "cost": float(C[np.arange(n), ch].mean()),
                     **{f"frac_{t}": float(cnt[k] / n) for k, t in enumerate(TIERS)}})
    return rows


def pick_points(val_rows: list[dict], acc_large: float) -> dict:
    accs = np.array([r["accuracy"] for r in val_rows])
    costs = np.array([r["cost"] for r in val_rows])
    lams = np.array([r["lam"] for r in val_rows])
    out = {}
    out["max_acc"] = float(lams[np.where(accs == accs.max())[0][-1]])
    ok = np.where(accs >= acc_large - 0.01)[0]
    out["match_large"] = float(lams[ok[-1]]) if len(ok) else None
    ok2 = np.where(costs <= 0.5)[0]
    out["half_cost"] = float(lams[ok2[np.argmax(accs[ok2])]]) if len(ok2) else None
    return out


def oracle(Y: np.ndarray, C: np.ndarray, cost_tiers: np.ndarray) -> dict:
    """Cheapest tier with label 1; small if none. Cost uses realized C."""
    n, K = Y.shape
    chosen = np.zeros(n, dtype=int)
    for i in range(n):
        good = np.where(Y[i] == 1)[0]
        chosen[i] = good[np.argmin(cost_tiers[good])] if len(good) else 0
    return {"accuracy": float(Y[np.arange(n), chosen].mean()),
            "cost": float(C[np.arange(n), chosen].mean()),
            **{f"frac_{t}": float((chosen == k).mean()) for k, t in enumerate(TIERS)}}


def baselines(Y: np.ndarray, C: np.ndarray, seed: int, n_random: int = 100) -> dict:
    rng = np.random.RandomState(seed)
    out = {}
    for k, t in enumerate(TIERS):
        out[f"always_{t}"] = {"accuracy": float(Y[:, k].mean()),
                              "cost": float(C[:, k].mean())}
    accs = [float(Y[np.arange(len(Y)), rng.randint(0, 3, len(Y))].mean())
            for _ in range(n_random)]
    out["random_uniform"] = {"accuracy": float(np.mean(accs)),
                             "cost": float(C.mean(axis=0).mean())}
    out["oracle"] = oracle(Y, C, C.mean(axis=0))
    return out


def cost_matched(Y: np.ndarray, C: np.ndarray, target_cost: float) -> dict | None:
    """large w.p. p else small, p chosen so E[cost] == target_cost."""
    cs, cl = float(C[:, 0].mean()), float(C[:, 2].mean())
    if not (cs <= target_cost <= cl):
        return None
    p = (target_cost - cs) / (cl - cs)
    return {"p_large": p,
            "accuracy": float(p * Y[:, 2].mean() + (1 - p) * Y[:, 0].mean())}


def row_at(rows: list[dict], lam: float) -> dict:
    return min(rows, key=lambda r: abs(r["lam"] - lam))


def force_mask(plans_path: Path, qid: np.ndarray, sid: np.ndarray) -> np.ndarray:
    """terminal or first (no depends_on) subtask -> forced to large."""
    forced = set()
    for rec in read_jsonl(plans_path):
        for st in rec["plan"]["subtasks"]:
            if st.get("is_terminal") or not st.get("depends_on"):
                forced.add((rec["qid"], st["id"]))
    return np.array([(str(q), str(s)) in forced for q, s in zip(qid, sid)])


def run(features_path: Path, plans_path: Path, out_dir: Path, seed: int) -> dict:
    z = np.load(features_path, allow_pickle=False)
    X, Y, C = z["X"].astype(np.float64), z["Y"].astype(np.float64), z["C"].astype(np.float64)
    split = z["split"].astype(str)
    masks = {s: split == s for s in ("fit", "val", "test")}
    Xs, Ys, Cs = ({s: v[masks[s]] for s in masks}
                  for v in (X, Y, C))
    cost_tiers = Cs["fit"].mean(axis=0)

    results = {"inputs": {"features": {"path": str(features_path),
                                       "sha256": file_sha256(features_path)},
                          "plans": str(plans_path)},
               "git_commit": git_commit(), "seed": seed,
               "cost_tiers": cost_tiers.tolist(), "tiers": list(TIERS),
               "ablations": {}, "regs": {}}

    models = {}
    for name, proj in ABLATIONS.items():
        reg, table = tune_reg(proj(Xs["fit"]), Ys["fit"], proj(Xs["val"]), Ys["val"],
                              cost_tiers)
        m = LinUCB(proj(Xs["fit"]).shape[1], reg=reg, cost=cost_tiers).fit(
            proj(Xs["fit"]), Ys["fit"])
        models[name] = m
        results["regs"][name] = reg
        results["ablations"][name] = {
            "reg_table": table,
            "val": arm_metrics(m, proj(Xs["val"]), Ys["val"]),
            "test": arm_metrics(m, proj(Xs["test"]), Ys["test"])}

    results["baseline"] = {s: baselines(Ys[s], Cs[s], seed) for s in ("val", "test")}
    acc_large_val = results["baseline"]["val"]["always_large"]["accuracy"]

    # lambda sweep + operating points (selected on val only)
    full = models["full"]
    fmask = force_mask(plans_path, z["qid"], z["sid"])
    curve_rows = []
    results["operating_points"] = {}
    for variant, fm in (("full", None), ("full_forced", fmask)):
        curves = {s: curve(full, Xs[s], Ys[s], Cs[s], force=fm[masks[s]] if fm is not None else None)
                  for s in ("val", "test")}
        for s in curves:
            for r in curves[s]:
                curve_rows.append({"model": variant, "split": s, **r})
        pts = pick_points(curves["val"], acc_large_val)
        results["operating_points"][variant] = {
            name: {"lam": lam, "val": row_at(curves["val"], lam),
                   "test": row_at(curves["test"], lam),
                   "cost_matched_random_test": cost_matched(Ys["test"], Cs["test"],
                                                          row_at(curves["test"], lam)["cost"])}
            for name, lam in pts.items() if lam is not None}

    out_dir.mkdir(parents=True, exist_ok=True)
    full.save(out_dir / "linucb.npz")
    with open(out_dir / "curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "split", "lam", "accuracy", "cost",
                                        "frac_small", "frac_medium", "frac_large"])
        w.writeheader()
        w.writerows(curve_rows)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def fmt(d: dict, key: str) -> str:
    return "  ".join(f"{t}:{d[key][t][ 'brier']:.3f}/{d[key][t]['auc']:.3f}"
                     if d[key][t]["auc"] is not None else f"{t}:{d[key][t]['brier']:.3f}/-"
                     for t in TIERS)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=Path("data/features/features.npz"))
    ap.add_argument("--plans", type=Path, default=Path("data/plans.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/bandit"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    res = run(args.features, args.plans, args.out, args.seed)

    print("chosen reg per ablation:", json.dumps(res["regs"]))
    print("\nper-arm Brier/AUC (val | test):")
    for name, ab in res["ablations"].items():
        print(f"  {name:6s} reg={res['regs'][name]:>8g}  val {fmt(ab, 'val')}  |  test {fmt(ab, 'test')}")
    print("\nbaselines (val | test):")
    for b, v in res["baseline"]["val"].items():
        t = res["baseline"]["test"][b]
        print(f"  {b:15s} acc {v['accuracy']:.3f} cost {v['cost']:.3f}  |  acc {t['accuracy']:.3f} cost {t['cost']:.3f}")
    print("\noperating points:")
    for variant, pts in res["operating_points"].items():
        for name, p in pts.items():
            cm = p["cost_matched_random_test"]
            print(f"  {variant:12s} {name:11s} lam={p['lam']:.4f}  "
                  f"val acc {p['val']['accuracy']:.3f} cost {p['val']['cost']:.3f}  |  "
                  f"test acc {p['test']['accuracy']:.3f} cost {p['test']['cost']:.3f}  "
                  f"mix s/m/l {p['test']['frac_small']:.2f}/{p['test']['frac_medium']:.2f}/{p['test']['frac_large']:.2f}  "
                  f"cmrand acc {cm['accuracy']:.3f}" if cm else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
