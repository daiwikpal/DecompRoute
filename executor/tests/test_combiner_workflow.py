import io
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import execution.escalation as escalation
import execution.workflow_executor as workflow

import test_combiner_control as control_fixtures


class TestCombinerWorkflow(unittest.TestCase):
    def setUp(self):
        # Reuse the candidate and reviewer fixtures already tested.
        self.fixture = control_fixtures.TestCombinerControl()
        self.fixture.setUp()

        self.schema = {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 2,
            "maxItems": 2,
        }

        self.synthesis_node = deepcopy(self.fixture.node)
        self.synthesis_node["result_schema"] = deepcopy(self.schema)
        self.synthesis_node["inputs"] = [
            {"from_id": "s1", "name": "first", "type": "number"},
            {"from_id": "s2", "name": "second", "type": "number"},
        ]

        self.decomposition = {
            "query": "Combine the supplied values.",
            "terminal_id": "s3",
            "subtasks": [
                self.parent_node("s1"),
                self.parent_node("s2"),
                self.synthesis_node,
            ],
        }
        self.tiers = {
            "s1": "small",
            "s2": "small",
            "s3": "small",
        }

    def parent_node(self, node_id):
        return {
            "id": node_id,
            "description": f"Produce the supplied value for {node_id}.",
            "task_type": "arithmetic",
            "output_type": "number",
            "output_name": f"value_{node_id}",
            "depends_on": [],
            "inputs": [],
            "impact_level": "low",
        }

    def ordinary_result(self, **kwargs):
        node = kwargs["node"]
        values = {"s1": 10, "s2": 20, "s3": [10, 20]}

        return {
            "node_id": node["id"],
            "subtask": node,
            "request_id": kwargs["request_id"],
            "status": "succeeded",
            "result": values[node["id"]],
            "accepted": True,
            "needs_review": False,
            "final_attempt_tier": kwargs["model_tier"],
            "executions": [{
                "request_id": kwargs["request_id"],
                "tier": kwargs["model_tier"],
                "purpose": "candidate",
                "model": "mock-parent",
                "status": "succeeded",
            }],
            "escalation": {
                "needs_review": False,
                "escalation_count": 0,
                "same_tier_retries": [],
                "budget_exhaustion_reason": None,
            },
            "accounting": {
                "model_call_count": 1,
                "executor_wall_clock_s": 0.0,
            },
        }

    async def generated_candidate(self, **kwargs):
        candidate = self.fixture.candidate()
        candidate["node_id"] = kwargs["node"]["id"]
        candidate["subtask"] = kwargs["node"]
        candidate["request_id"] = kwargs["request_id"]
        return candidate

    def run_workflow(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return workflow.execute_workflow(
                decomposition=deepcopy(self.decomposition),
                initial_tiers=self.tiers,
                output_dir=None,
                supervisor=self.fixture.supervisor,
                escalation_policy=self.fixture.resolver,
                **kwargs,
            )

    def test_enabled_routes_synthesis_and_preserves_schema(self):
        with (
            patch.object(
                workflow,
                "execute_with_escalation",
                side_effect=self.ordinary_result,
            ) as ordinary,
            patch.object(
                escalation,
                "generate_combiner_candidate",
                new_callable=AsyncMock,
            ) as generate,
            patch.object(
                escalation,
                "_invoke_supervisor",
                return_value=self.fixture.review(),
            ) as review,
        ):
            generate.side_effect = self.generated_candidate

            result = self.run_workflow(enable_combiner=True)

            self.assertEqual(ordinary.call_count, 2)
            self.assertEqual(
                [
                    call.kwargs["node"]["id"]
                    for call in ordinary.call_args_list
                ],
                ["s1", "s2"],
            )

            generate.assert_awaited_once()
            review.assert_called_once()

            forwarded = generate.await_args.kwargs
            self.assertEqual(
                forwarded["node"]["result_schema"],
                self.schema,
            )
            self.assertEqual(
                forwarded["parent_results"]["s1"]["result"],
                10,
            )
            self.assertEqual(
                forwarded["parent_results"]["s2"]["result"],
                20,
            )

            review.assert_called_once()
            self.assertEqual(
                forwarded["node"]["inputs"][0]["result"],
                10,
            )
            self.assertEqual(
                forwarded["node"]["inputs"][1]["result"],
                20,
            )

        self.assertEqual(result["status"], "succeeded")
        self.assertFalse(result["needs_review"])
        self.assertEqual(result["final_answer"], [10, 20])
        self.assertEqual(
            result["node_results"]["s3"]["execution_route"],
            "combiner",
        )
        self.assertTrue(result["node_results"]["s3"]["accepted"])

        summary = result["execution_summary"]
        self.assertEqual(summary["combiner_node_count"], 1)
        self.assertEqual(summary["combiner_model_call_count"], 1)
        self.assertEqual(summary["reviewer_model_call_count"], 1)
        self.assertEqual(summary["model_call_count"], 4)
        self.assertTrue(summary["accounting_complete"])

    def test_disabled_and_default_use_ordinary_execution(self):
        cases = [
            ("default", {}),
            ("explicit_false", {"enable_combiner": False}),
        ]

        for label, kwargs in cases:
            with self.subTest(case=label):
                with (
                    patch.object(
                        workflow,
                        "execute_with_escalation",
                        side_effect=self.ordinary_result,
                    ) as ordinary,
                    patch.object(
                        workflow,
                        "execute_combiner_node",
                    ) as combiner,
                ):
                    result = self.run_workflow(**kwargs)

                    self.assertEqual(ordinary.call_count, 3)
                    combiner.assert_not_called()

                self.assertEqual(result["status"], "succeeded")
                self.assertFalse(result["combiner_enabled"])
                self.assertEqual(result["final_answer"], [10, 20])
                self.assertEqual(
                    result["node_results"]["s3"]["execution_route"],
                    "ordinary_executor",
                )
                self.assertEqual(
                    result["execution_summary"]["combiner_node_count"],
                    0,
                )

    def test_reviewer_errors_propagate_without_regeneration(self):
        with (
            patch.object(
                workflow,
                "execute_with_escalation",
                side_effect=self.ordinary_result,
            ),
            patch.object(
                escalation,
                "generate_combiner_candidate",
                new_callable=AsyncMock,
            ) as generate,
            patch.object(
                escalation,
                "_invoke_supervisor",
            ) as review,
        ):
            generate.side_effect = self.generated_candidate
            review.side_effect = [
                self.fixture.review(error=True),
                self.fixture.review(error=True),
            ]

            result = self.run_workflow(
                enable_combiner=True,
                stop_on_review=True,
            )

            generate.assert_awaited_once()
            self.assertEqual(review.call_count, 2)

        self.assertEqual(result["status"], "needs_review")
        self.assertTrue(result["needs_review"])
        self.assertEqual(result["stopped_at"], "s3")
        self.assertIsNone(result["final_answer"])

        synthesis = result["node_results"]["s3"]
        self.assertEqual(synthesis["status"], "succeeded")
        self.assertEqual(synthesis["result"], [10, 20])
        self.assertFalse(synthesis["accepted"])
        self.assertIn("supervisor_error", synthesis["review_reasons"])
        self.assertEqual(
            synthesis["escalation"]["escalation_count"],
            0,
        )

        # The candidate is retained even though final acceptance is withheld.
        self.assertEqual(result["outputs"]["s3"], [10, 20])

        summary = result["execution_summary"]
        self.assertEqual(summary["combiner_model_call_count"], 1)
        self.assertEqual(summary["reviewer_model_call_count"], 2)
        self.assertEqual(summary["model_call_count"], 5)


if __name__ == "__main__":
    unittest.main()