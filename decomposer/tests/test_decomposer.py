from types import SimpleNamespace

import pytest

from decomposer import (
    Decomposer,
    DecomposerConfig,
    ImpactLevel,
    PlanDraft,
    PlanError,
    build_plan,
    repair_draft,
)

QUERY = "test question"


def draft(*subtasks):
    return PlanDraft.model_validate(
        {
            "subtasks": [
                {
                    "id": sid,
                    "description": f"do {sid}",
                    "task_type": "reasoning",
                    "output_name": f"out_{sid}",
                    "output_type": "text",
                    "depends_on": deps,
                    "complexity": 2,
                }
                for sid, deps in subtasks
            ]
        }
    )


def plan_from(*subtasks, max_subtasks=6):
    d, repairs = repair_draft(QUERY, draft(*subtasks), max_subtasks)
    return build_plan(QUERY, d), repairs


def test_chain_impact_decreases_downstream():
    plan, repairs = plan_from(("s1", []), ("s2", ["s1"]), ("s3", ["s2"]), ("s4", ["s3"]))
    assert repairs == []
    assert plan.terminal_id == "s4"
    scores = [plan.get(s).dependency_impact for s in ["s1", "s2", "s3", "s4"]]
    assert scores == sorted(scores, reverse=True)
    assert all(s.is_bottleneck for s in plan.subtasks)
    assert plan.get("s1").impact_level == ImpactLevel.VERY_HIGH
    assert plan.get("s4").impact_level == ImpactLevel.HIGH


def test_parallel_branches_are_not_bottlenecks():
    plan, _ = plan_from(("s1", []), ("s2", ["s1"]), ("s3", ["s1"]), ("s4", ["s2", "s3"]))
    assert plan.get("s1").is_bottleneck
    assert not plan.get("s2").is_bottleneck
    assert not plan.get("s3").is_bottleneck
    assert plan.get("s2").impact_level == ImpactLevel.LOW
    assert [i.name for i in plan.get("s4").inputs] == ["out_s2", "out_s3"]


def test_independent_sources_are_not_bottlenecks():
    plan, _ = plan_from(("s1", []), ("s2", []), ("s3", ["s1", "s2"]))
    assert not plan.get("s1").is_bottleneck
    assert plan.get("s3").is_bottleneck


def test_multiple_sinks_get_synthesis_node():
    plan, repairs = plan_from(("s1", []), ("s2", ["s1"]), ("s3", ["s1"]))
    assert plan.terminal_id == "s_final"
    assert plan.get("s_final").depends_on == ["s2", "s3"]
    assert QUERY in plan.get("s_final").description
    assert any("synthesis" in r for r in repairs)


def test_unknown_and_self_dependencies_dropped():
    plan, repairs = plan_from(("s1", ["s1", "s9"]), ("s2", ["s1"]))
    assert plan.get("s1").depends_on == []
    assert len(repairs) == 2


def test_cycle_rejected():
    with pytest.raises(PlanError, match="cycle"):
        plan_from(("s1", ["s2"]), ("s2", ["s1"]))


def test_too_many_subtasks_rejected():
    with pytest.raises(PlanError):
        plan_from(*[(f"s{i}", []) for i in range(4)], max_subtasks=3)


def test_synthesis_node_counts_towards_limit():
    # three sinks plus the added s_final is four subtasks
    with pytest.raises(PlanError, match="limit"):
        plan_from(("s1", []), ("s2", []), ("s3", []), max_subtasks=3)
    plan, _ = plan_from(("s1", []), ("s2", []), ("s3", []), max_subtasks=4)
    assert len(plan) == 4


def described(query, *descriptions):
    """A chain s1 -> s2 -> ... with the given descriptions, repaired and built."""
    d = draft(*[(f"s{i}", [f"s{i - 1}"] if i > 1 else []) for i in range(1, len(descriptions) + 1)])
    for s, text in zip(d.subtasks, descriptions):
        s.description = text
    d, _ = repair_draft(query, d, 6)
    return build_plan(query, d)


def test_numbers_dropped_from_question_rejected():
    query = "Billy weighs 9 pounds more than Brad. Brad weighs 5 pounds more than Carl. Carl weighs 1,450 pounds."
    with pytest.raises(PlanError, match=r"\['5'\]"):
        described(query, "Carl weighs 1450 pounds. How much does Brad weigh?", "Add 9 to {brad}.")
    described(query, "Carl weighs 1450 pounds and Brad 5 more. Brad's weight?", "Add 9 to {brad}.")


def test_number_check_ignores_options_and_context():
    mc = "Which is largest?\n\nA. 10\nB. 20\nC. 30"
    described(mc, "Compare the options.", "Pick the letter.")
    hotpot = "Who wrote it?\n\nContext paragraphs:\n\nBook: written in 1999 by Ann."
    described(hotpot, "Find the book.", "Find its author.")


def test_single_node_skips_number_check():
    plan, _ = plan_from(("s1", []))
    assert len(plan) == 1  # description is replaced by the query, nothing to check


def test_single_node_uses_original_query():
    plan, _ = plan_from(("s1", []))
    assert plan.get("s1").description == QUERY
    assert plan.get("s1").impact_level == ImpactLevel.VERY_HIGH


def test_lenient_parsing_of_small_model_output():
    d = PlanDraft.model_validate(
        {"subtasks": [{"id": 1, "description": "x", "task_type": "Math", "output_name": "Total Cost",
                       "output_type": "integer", "depends_on": "", "complexity": 9}]}
    )
    s = d.subtasks[0]
    assert (s.id, s.task_type.value, s.output_name, s.output_type.value, s.complexity) == (
        "1", "reasoning", "total_cost", "text", 5)


class FakeClient:
    """Stands in for the OpenAI client; returns canned outputs in order."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        content = self.outputs.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        )


def test_decomposer_retries_then_succeeds():
    good = draft(("s1", []), ("s2", ["s1"])).model_dump_json()
    result = Decomposer(DecomposerConfig(max_attempts=2), client=FakeClient(["not json", good])).decompose(QUERY)
    assert not result.plan.is_fallback
    assert len(result.plan) == 2
    assert result.calls[0].error and result.calls[1].error is None
    assert result.prompt_tokens == 200


def test_decomposer_falls_back_to_single_node():
    cyclic = draft(("s1", ["s2"]), ("s2", ["s1"])).model_dump_json()
    result = Decomposer(DecomposerConfig(max_attempts=2), client=FakeClient(["{}", cyclic])).decompose(QUERY)
    assert result.plan.is_fallback
    assert len(result.plan) == 1
    assert result.plan.get("s1").description == QUERY
