from execution import workflow_executor


def test_workflow_passes_supervisor_and_policy_to_node_executor(monkeypatch):
    seen = {}

    def fake_execute(**kwargs):
        seen.update(kwargs)
        return {
            "status": "succeeded",
            "result": 42,
            "accepted": True,
            "needs_review": False,
            "executions": [],
            "final_attempt_tier": "small",
            "escalation": {"needs_review": False},
            "router_feedback": {"confidence": 0.94, "is_correct": True},
            "accounting": {
                "model_call_count": 0,
            },
        }

    monkeypatch.setattr(workflow_executor, "execute_with_escalation", fake_execute)
    supervisor = object()
    policy = object()
    decomposition = {
        "query": "test query",
        "subtasks": [{
            "id": "s1",
            "description": "Return 42.",
            "output_type": "number",
            "depends_on": [],
            "inputs": [],
            "impact_level": "low",
        }],
        "terminal_id": "s1",
    }
    result = workflow_executor.execute_workflow(
        decomposition,
        {"s1": "small"},
        output_dir=None,
        supervisor=supervisor,
        escalation_policy=policy,
    )
    assert seen["supervisor"] is supervisor
    assert seen["escalation_policy"] is policy
    assert result["final_answer"] == 42
    assert result["router_feedback"] == {
        "s1": {"confidence": 0.94, "is_correct": True}
    }
    assert result["execution_summary"]["router_feedback_count"] == 1
