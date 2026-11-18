import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import execution.escalation as escalation


class TestCombinerControl(unittest.TestCase):
    def setUp(self):
        self.node = {
            "id": "s3",
            "description": "Return the supplied values as a list.",
            "task_type": "synthesis",
            "output_type": "list",
            "output_name": "combined_values",
            "depends_on": ["s1", "s2"],
            "inputs": [],
            "impact_level": "low",
        }

        self.policy = SimpleNamespace(
            max_attempts=1,
            max_model_calls=3,
            max_wall_clock_s=60,
        )
        self.resolver = SimpleNamespace(
            resolve=lambda node, tier: self.policy
        )

        self.supervisor = SimpleNamespace(enabled=True)

    def candidate(self):
        return {
            "node_id": "s3",
            "subtask": self.node,
            "request_id": "test-s3",
            "execution_route": "combiner",
            "status": "succeeded",
            "result": [10, 20],
            "confidence": None,
            "candidate_confidence": None,
            "effective_confidence": None,
            "effective_confidence_source": "unknown",
            "combination_confidence": 0.95,
            "combination_confidence_reason": "Consistent inputs.",
            "parent_confidences": [],
            "parent_review_task_ids": [],
            "combiner": {
                "partial_task_ids": [],
                "failed_task_ids": [],
                "unexecuted_task_ids": [],
            },
            "executions": [{
                "request_id": "combiner-test",
                "tier": "combiner",
                "model": "mock-combiner",
                "status": "succeeded",
                "result_value": [10, 20],
            }],
            "error": None,
        }

    def review(self, *, error=False):
        return {
            "review_status": "error" if error else "completed",
            "verdict": "uncertain" if error else "pass",
            "confidence": None if error else 0.99,
            "executions": [{
                "request_id": "review-test",
                "tier": "reviewer",
                "model": "mock-reviewer",
                "status": "failed" if error else "succeeded",
            }],
        }

    def run_node(self):
        return escalation.execute_combiner_node(
            node=self.node,
            parent_outputs={"s1": 10, "s2": 20},
            parent_results={},
            original_query="Combine the supplied values.",
            model_tier="small",
            request_id="test-s3",
            supervisor=self.supervisor,
            escalation_policy=self.resolver,
            output_dir=None,
        )

    def test_pass_is_accepted(self):
        with (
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
            generate.return_value = self.candidate()
            review.return_value = self.review()

            result = self.run_node()

            generate.assert_awaited_once()
            review.assert_called_once()

        self.assertEqual(result["result"], [10, 20])
        self.assertIsInstance(result["result"], list)
        self.assertTrue(result["accepted"])
        self.assertFalse(result["needs_review"])
        self.assertIsNone(result["confidence"])
        self.assertEqual(result["accounting"]["model_call_count"], 2)

    def test_reviewer_error_retries_without_regeneration(self):
        with (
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
            generate.return_value = self.candidate()
            review.side_effect = [
                self.review(error=True),
                self.review(),
            ]

            result = self.run_node()

            generate.assert_awaited_once()
            self.assertEqual(review.call_count, 2)

        self.assertTrue(result["accepted"])
        self.assertFalse(result["needs_review"])
        self.assertEqual(result["accounting"]["model_call_count"], 3)
        self.assertEqual(result["escalation"]["escalation_count"], 0)

    def test_two_reviewer_errors_require_review(self):
        with (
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
            generate.return_value = self.candidate()
            review.side_effect = [
                self.review(error=True),
                self.review(error=True),
            ]

            result = self.run_node()

            generate.assert_awaited_once()
            self.assertEqual(review.call_count, 2)

        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["result"], [10, 20])
        self.assertFalse(result["accepted"])
        self.assertTrue(result["needs_review"])
        self.assertIn("supervisor_error", result["review_reasons"])
        self.assertEqual(result["accounting"]["model_call_count"], 3)
        self.assertEqual(result["escalation"]["escalation_count"], 0)


if __name__ == "__main__":
    unittest.main()