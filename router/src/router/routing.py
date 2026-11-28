"""Router: a callable per-subtask model picker (routing only, no execution).

`Router.route_plan(plan)` turns a decomposer plan into {sid: Decision}: one
Featurizer.transform call per plan (all subtasks batched), then LinUCB
`select` with `argmax_k ucb_k(x) - lam * cost_k`. `Router.route_subtask(query,
subtask)` scores one subtask on its own — it needs reach/is_bottleneck/
is_terminal on the subtask itself, since a lone subtask has no DAG to derive
them from. `router(plan)` returns {sid: tier}, which the caller passes to the
executor. `Router.update(decisions, rewards)` applies the online bandit
update for whatever reward source the caller chose (per-subtask supervisor
verdict, or final-answer correctness broadcast to every routed subtask).

`force_large` pins subtask classes onto the large tier: "terminal" (the
plan's terminal node / a lone subtask's is_terminal flag) and/or "first"
(subtasks with empty depends_on). In route_plan, subtasks missing
reach/is_bottleneck get them computed from the plan's DAG
(decomposer.dag.compute_impact); is_terminal falls back to terminal_id.

CLI (routing only, no model calls):
  python -m router --qid gsm8k-01380 --lam 0.15 --force terminal,first
  python -m router --qid gsm8k-01380 --json
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import networkx as nx
import numpy as np
from decomposer.dag import compute_impact

from .featurizer import Featurizer
from .linucb import LinUCB
from .tiers import MODEL_BY_TIER, TIERS

FORCE_KINDS = ("terminal", "first")

_REQUIRED_FIELDS = ("reach", "is_bottleneck", "is_terminal")

# <project>/data/{bandit,features}: the project folder (src/router/routing.py -> up 2).
PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_BANDIT_DIR = PROJECT_DIR / "data" / "bandit"
DEFAULT_FEATURES_DIR = PROJECT_DIR / "data" / "features"


@dataclass
class Decision:
    sid: str
    tier: str
    model: str
    p: dict[str, float]
    utility: dict[str, float]
    forced: bool
    x: np.ndarray = field(repr=False)

    def to_dict(self) -> dict:
        return {"sid": self.sid, "tier": self.tier, "model": self.model,
                "p": self.p, "utility": self.utility, "forced": self.forced}


def _plan_dict(plan) -> dict:
    """Accept a decomposer Plan, a plain dict, or a plans.jsonl row."""
    if hasattr(plan, "model_dump"):
        return plan.model_dump(mode="json")
    if isinstance(plan, dict) and "plan" in plan and "subtasks" not in plan:
        return plan["plan"]
    return plan


def _graph(subtasks: list[dict]) -> nx.DiGraph:
    G = nx.DiGraph()
    for s in subtasks:
        G.add_node(s["id"])
        G.add_edges_from((p, s["id"]) for p in s.get("depends_on") or [])
    return G


class Router:
    def __init__(self, bandit: LinUCB, featurizer: Featurizer, lam: float,
                 force_large: Iterable[str] = (),
                 models: dict[str, str] = MODEL_BY_TIER):
        bad = set(force_large) - set(FORCE_KINDS)
        if bad:
            raise ValueError(f"force_large values must be in {FORCE_KINDS}, got {sorted(bad)}")
        self.bandit = bandit
        self.featurizer = featurizer
        self.lam = float(lam)
        self.force_large = tuple(force_large)
        self.models = dict(models)

    @classmethod
    def load(cls, bandit_dir: str | Path | None = None,
             features_dir: str | Path | None = None,
             lam: float | None = None, force_large: Iterable[str] = (),
             alpha: float | None = None, embed=None) -> "Router":
        bandit_dir = Path(bandit_dir) if bandit_dir else DEFAULT_BANDIT_DIR
        features_dir = Path(features_dir) if features_dir else DEFAULT_FEATURES_DIR
        bandit = LinUCB.load(bandit_dir / "linucb.npz")
        if alpha is not None:
            bandit.alpha = float(alpha)
        featurizer = Featurizer.load(features_dir / "featurizer.npz", embed=embed)
        if lam is None:
            rj = bandit_dir / "results.json"
            try:
                lam = json.loads(rj.read_text())["operating_points"]["full"]["max_acc"]["lam"]
            except (OSError, KeyError, json.JSONDecodeError, TypeError) as e:
                raise ValueError(
                    f"no lam given and could not read operating_points.full.max_acc.lam "
                    f"from {rj} ({e}); pass lam explicitly") from e
        return cls(bandit, featurizer, lam, force_large)

    def _decide(self, query: str, feats: list[dict], plan_ctx: dict | None = None) -> list[Decision]:
        """feats: dicts with id/description/reach/is_bottleneck/is_terminal/depends_on."""
        X = self.featurizer.transform(query, feats, plan_ctx)
        force = np.array(
            [("terminal" in self.force_large and f["is_terminal"])
             or ("first" in self.force_large and not (f.get("depends_on") or []))
             for f in feats],
            dtype=bool,
        )
        pred = self.bandit.predict(X)
        utility = self.bandit.ucb(X) - self.lam * self.bandit.cost[None, :]
        chosen = self.bandit.select(X, self.lam, force=force)
        out = []
        for i, f in enumerate(feats):
            tier = self.bandit.tiers[int(chosen[i])]
            out.append(Decision(
                sid=f["id"], tier=tier, model=self.models[tier],
                p={t: float(pred[i, k]) for k, t in enumerate(self.bandit.tiers)},
                utility={t: float(utility[i, k]) for k, t in enumerate(self.bandit.tiers)},
                forced=bool(force[i]), x=X[i]))
        return out

    def route_plan(self, plan) -> dict[str, Decision]:
        plan = _plan_dict(plan)
        subtasks = plan["subtasks"]
        impact = {}
        if any("reach" not in s or "is_bottleneck" not in s for s in subtasks):
            impact = compute_impact(_graph(subtasks), plan["terminal_id"])
        feats = [
            {**s,
             "reach": s["reach"] if "reach" in s else impact[s["id"]]["reach"],
             "is_bottleneck": s["is_bottleneck"] if "is_bottleneck" in s else impact[s["id"]]["is_bottleneck"],
             "is_terminal": s.get("is_terminal", s["id"] == plan["terminal_id"]),
             "depends_on": s.get("depends_on") or []}
            for s in subtasks
        ]
        return {d.sid: d for d in self._decide(plan["query"], feats, plan)}

    def route_subtask(self, query: str, subtask) -> Decision:
        """Route one subtask without its plan. Needs reach/is_bottleneck/
        is_terminal on the subtask; a lone subtask can't derive them."""
        s = subtask.model_dump(mode="json") if hasattr(subtask, "model_dump") else dict(subtask)
        missing = [f for f in _REQUIRED_FIELDS if f not in s]
        if missing:
            raise ValueError(
                f"route_subtask needs {missing} on the subtask; a lone subtask "
                "can't derive them from a plan DAG — use route_plan instead")
        return self._decide(query, [s])[0]

    # Backwards-compatible alias.
    def route(self, plan) -> dict[str, Decision]:
        return self.route_plan(plan)

    def __call__(self, plan) -> dict[str, str]:
        """{sid: tier} — the caller passes this to the executor."""
        return {sid: d.tier for sid, d in self.route_plan(plan).items()}

    def update(self, decisions: dict[str, Decision], rewards: dict[str, float]) -> None:
        for sid, reward in rewards.items():
            if sid not in decisions:
                continue
            d = decisions[sid]
            self.bandit.update(d.x, self.bandit.tiers.index(d.tier), reward)

    def update_arms(self, decisions: dict[str, Decision], items: list[dict]) -> None:
        """Credit arbitrary tiers (e.g. escalated/cross-checked) — items from
        feedback.rewards_from_workflow; the subtask's context x is reused."""
        for item in items:
            sid = item.get("sid")
            if sid not in decisions or item.get("tier") not in self.bandit.tiers:
                continue
            self.bandit.update(decisions[sid].x,
                               self.bandit.tiers.index(item["tier"]),
                               float(item["reward"]))

    def save(self, path: str | Path) -> None:
        self.bandit.save(path)
