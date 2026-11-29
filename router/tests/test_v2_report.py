from warmstart.v2_report import aggregate, live_rows, paired


def test_live_report_counts_planner_reviewer_combiner_and_real_outcomes():
    plan = {
        "qid": "q1", "source": "gsm8k", "latency_s": 2.0,
        "calls": [{"model": "qwen2.5:14b", "prompt_tokens": 100,
                   "completion_tokens": 20, "latency_s": 1.5}],
    }
    record = {
        "source": "gsm8k", "mode": "adaptive", "alpha": 0,
        "escalation": "off", "combiner_enabled": True, "correct": 0,
        "route_execute_wall_s": 3.0, "status": "succeeded", "accounting_complete": True,
        "tiers": {"a": "small", "b": "large"}, "combiner_node_ids": ["b"],
        "updates": [{"sid": "a"}],
        "executions": [
            {"tier": "reviewer", "model": "gemma4:12b", "prompt_tokens": 10,
             "completion_tokens": 5, "latency_s": 1.0},
            {"tier": "combiner", "model": "qwen3:4b-instruct", "prompt_tokens": 30,
             "completion_tokens": 10, "latency_s": 0.5},
        ],
    }
    rows = live_rows("adaptive_v2", {"q1": plan}, {"q1": record})
    assert rows[0]["assigned_small"] == 1
    assert rows[0]["assigned_large"] == 0
    assert rows[0]["applied_updates"] == 1
    result = aggregate(rows, "all")
    assert result["accuracy"] == 0
    assert result["cost_k_per_q"] == 2.02
    assert result["combiner_calls"] == 1
    assert result["total_tokens_per_q"] == 175
    assert result["latency_p50_s"] == 5
    assert result["output_tokens_per_call_second"] == 35 / 3


def test_paired_counts_changes_on_the_same_question():
    def rows(name, outcomes):
        return [{"policy": name, "cost_k": 3, "correct": v} for v in outcomes]

    result = paired(rows("frozen_v2", [0, 1, 1, 0, 0]),
                    rows("adaptive_v2", [1, 0, 1, 1, 1]), "all")
    assert (result["wins"], result["losses"], result["ties"]) == (3, 1, 1)
    assert result["accuracy_delta_pp"] == 40
    assert result["exact_mcnemar_p"] == 0.625
