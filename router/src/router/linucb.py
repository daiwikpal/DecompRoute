"""LinUCB: one ridge regression per tier, warm-started on the swap labels.

Each arm k keeps A[k] = reg*I + sum x_aug x_aug^T and b[k] = sum y x_aug with
x_aug = [x, 1.0] (intercept appended and regularized like every other
feature). `fit` is the closed-form warm start where every arm sees every row
(full-information labels). `update` is the online bandit Sherman-Morrison
step used at deployment time. `select` picks
argmax_k ucb_k(x) - lam * cost_k (ties -> cheaper tier); `cost` is the
per-tier expected cost (fit-split mean of C), since realized tokens are
unknown at decision time. `force` masks rows onto "large".

Used by fit_bandit (offline) and later by the online router. Saves as npz,
no pickle.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .tiers import TIERS


class LinUCB:
    def __init__(self, n_features: int, tiers=TIERS, reg: float = 1.0,
                 alpha: float = 0.0, cost: np.ndarray | None = None):
        self.tiers = tuple(tiers)
        self.d = n_features + 1
        self.reg = float(reg)
        self.alpha = float(alpha)
        self.cost = (np.asarray(cost, dtype=np.float64) if cost is not None
                     else np.zeros(len(self.tiers)))
        self.A = np.tile(np.eye(self.d) * self.reg, (len(self.tiers), 1, 1))
        self.b = np.zeros((len(self.tiers), self.d))
        self.A_inv = np.tile(np.eye(self.d) / self.reg, (len(self.tiers), 1, 1))
        self.theta = np.zeros((len(self.tiers), self.d))

    def _aug(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        if X.shape[1] != self.d - 1:
            raise ValueError(f"expected {self.d - 1} features, got {X.shape[1]}")
        return np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "LinUCB":
        """Warm start: closed-form ridge per arm, every arm sees every row."""
        Xa = self._aug(X)
        Y = np.asarray(Y, dtype=np.float64)
        gram = Xa.T @ Xa
        A_full = self.reg * np.eye(self.d) + gram
        A_inv_full = np.linalg.inv(A_full)
        for k in range(len(self.tiers)):
            self.A[k] = A_full
            self.b[k] = Xa.T @ Y[:, k]
            self.A_inv[k] = A_inv_full
            self.theta[k] = self.A_inv[k] @ self.b[k]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """(n, K) unclipped linear probability estimates."""
        Xa = self._aug(X)
        return Xa @ self.theta.T

    def ucb(self, X: np.ndarray) -> np.ndarray:
        Xa = self._aug(X)
        means = Xa @ self.theta.T
        if self.alpha == 0:
            return means
        for k in range(len(self.tiers)):
            var = np.einsum("ij,jk,ik->i", Xa, self.A_inv[k], Xa)
            means[:, k] += self.alpha * np.sqrt(np.maximum(var, 0.0))
        return means

    def select(self, X: np.ndarray, lam: float, cost: np.ndarray | None = None,
               force: np.ndarray | None = None) -> np.ndarray:
        """argmax_k ucb_k - lam*cost_k; ties -> cheaper tier; force -> large."""
        c = self.cost if cost is None else np.asarray(cost, dtype=np.float64)
        utility = self.ucb(X) - lam * c[None, :]
        chosen = np.argmax(utility, axis=1)  # np.argmax: first max -> cheaper
        if force is not None:
            chosen = np.asarray(chosen)
            chosen[np.asarray(force, dtype=bool)] = self.tiers.index("large")
        return chosen

    def update(self, x: np.ndarray, arm: int, reward: float) -> None:
        """Online bandit update of one arm (Sherman-Morrison on A_inv)."""
        xa = self._aug(np.asarray(x))[0]
        A_inv = self.A_inv[arm]
        v = A_inv @ xa
        self.A_inv[arm] = A_inv - np.outer(v, v) / (1.0 + xa @ v)
        self.A[arm] += np.outer(xa, xa)
        self.b[arm] += reward * xa
        self.theta[arm] = self.A_inv[arm] @ self.b[arm]

    def save(self, path: str | Path) -> None:
        np.savez(path, A=self.A, b=self.b, reg=np.array(self.reg),
                 alpha=np.array(self.alpha), cost=self.cost,
                 tiers=np.array(self.tiers))

    @classmethod
    def load(cls, path: str | Path) -> "LinUCB":
        z = np.load(path, allow_pickle=False)
        m = cls(n_features=int(z["A"].shape[1]) - 1,
                tiers=tuple(str(t) for t in z["tiers"]),
                reg=float(z["reg"]), alpha=float(z["alpha"]), cost=z["cost"])
        m.A = z["A"].astype(np.float64).copy()
        m.b = z["b"].astype(np.float64).copy()
        for k in range(len(m.tiers)):
            m.A_inv[k] = np.linalg.inv(m.A[k])
            m.theta[k] = m.A_inv[k] @ m.b[k]
        return m
