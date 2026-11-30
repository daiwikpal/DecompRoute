"""rewards_from_workflow + Router.update_arms: escalation/cross-check credit."""
from __future__ import annotations

import numpy as np

from router.feedback import rewards_from_workflow
from router.routing import Router


class D:
    def __init__(self, tier="small", forced=False, x=None):
        self.tier, self.forced = tier, forced
        self.x = np.asarray(x if x is not None else [1.0, 0.0])


def decs(**kw):
    return {sid: D(**v) for sid, v in kw.items()}


def attempt(purpose="execution", tier="small", fb={"is_correct": False, "confidence": 0.9}):
    return {"purpose": purpose, "tier": tier,
            "supervision": {"router_feedback": fb}}


def wf(attempts, route="model", sid="s1"):
    return {"node_results": {sid: {"execution_route": route,
                                   "escalation": {"attempts": attempts}}}}


def test_small_fail_medium_pass_two_items():
    d = decs(s1={"tier": "small"})
    items = rewards_from_workflow(d, wf([
        attempt(tier="small", fb={"is_correct": False, "confidence": 0.9}),
        attempt(tier="medium", fb={"is_correct": True, "confidence": 0.7}),
    ]))
    assert [(i["tier"], i["reward"], i["source"]) for i in items] == [
        ("small", 0.0, "assigned"), ("medium", 1.0, "escalated")]


def test_update_arms_hits_right_arm_same_x():
    class FakeBandit:
        tiers = ("small", "medium", "large")
        calls = []

        def update(self, x, arm, reward):
            self.calls.append((tuple(x), arm, reward))

    r = Router.__new__(Router)
    r.bandit = FakeBandit()
    d = decs(s1={"tier": "small", "x": [3.0, 4.0]})
    items = rewards_from_workflow(d, wf([
        attempt(tier="small", fb={"is_correct": False}),
        attempt(tier="medium", fb={"is_correct": True}),
    ]))
    r.update_arms(d, items)
    assert r.bandit.calls == [((3.0, 4.0), 0, 0.0), ((3.0, 4.0), 1, 1.0)]


def test_uncertain_review_no_item():
    d = decs(s1={"tier": "small"})
    for fb in (None, {"is_correct": None}, {"verdict": "uncertain"},
               {"is_correct": "maybe"}):
        items = rewards_from_workflow(d, wf([attempt(fb=fb)]))
        assert items == [], fb


def test_confidence_none_counts_as_zero():
    d = decs(s1={"tier": "small"})
    items = rewards_from_workflow(
        d, wf([attempt(fb={"is_correct": False, "confidence": None})]))
    assert items == [{"sid": "s1", "tier": "small", "reward": 0.0,
                      "source": "assigned", "confidence": 0.0}]


def test_combiner_route_and_forced_skipped():
    d = decs(s1={"tier": "small"})
    assert rewards_from_workflow(d, wf([attempt()], route="combiner")) == []
    d["s1"].forced = True
    assert rewards_from_workflow(d, wf([attempt()])) == []


def test_no_decision_sid_skipped():
    assert rewards_from_workflow({}, wf([attempt()])) == []


def test_dedupe_first_conclusive_per_tier():
    d = decs(s1={"tier": "small"})
    items = rewards_from_workflow(d, wf([
        attempt(tier="small", fb=None),                       # inconclusive
        attempt(tier="small", fb={"is_correct": True}),       # first conclusive
        attempt(tier="small", fb={"is_correct": False}),      # dup -> ignored
    ]))
    assert [(i["tier"], i["reward"]) for i in items] == [("small", 1.0)]


def test_cross_check_source_and_ensemble_skipped():
    d = decs(s1={"tier": "small"})
    items = rewards_from_workflow(d, wf([
        attempt(tier="small", fb={"is_correct": True}),
        attempt(purpose="cross_check", tier="medium", fb={"is_correct": False}),
        attempt(tier="ensemble", fb={"is_correct": True}),
        attempt(purpose="combiner_synthesis", tier="large", fb={"is_correct": True}),
    ]))
    assert [(i["tier"], i["reward"], i["source"]) for i in items] == [
        ("small", 1.0, "assigned"), ("medium", 0.0, "cross_check")]
