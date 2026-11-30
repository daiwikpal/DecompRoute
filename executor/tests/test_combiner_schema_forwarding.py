import unittest
from copy import deepcopy
from unittest.mock import AsyncMock, patch

import execution.combiner_adapter as adapter


class TestCombinerSchemaForwarding(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.schema = {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 2,
            "maxItems": 2,
        }

        self.node = {
            "id": "s3",
            "description": "Return the supplied values as a flat numeric list.",
            "task_type": "synthesis",
            "output_type": "list",
            "output_name": "combined_values",
            "depends_on": ["s1", "s2"],
            "inputs": [],
            "impact_level": "low",
            "result_schema": deepcopy(self.schema),
        }

        self.parents = {
            "s1": {
                "status": "succeeded",
                "result": 86.4,
                "accepted": True,
                "needs_review": False,
            },
            "s2": {
                "status": "succeeded",
                "result": 20.0,
                "accepted": True,
                "needs_review": False,
            },
        }

    def response(self, *, failed=False):
        return {
            "status": "failed" if failed else "succeeded",
            "result_type": "list",
            "result_value": None if failed else [86.4, 20.0],
            "combination_confidence": None if failed else 0.95,
            "executions": [{
                "request_id": "mock-combiner-call",
                "tier": "combiner",
                "model": "mock-model",
                "status": "failed" if failed else "succeeded",
                "error": "Schema rejected result." if failed else None,
            }],
            "error": "Schema rejected result." if failed else None,
        }

    async def run_candidate(self):
        return await adapter.generate_combiner_candidate(
            node=self.node,
            parent_results=self.parents,
            original_query="Combine supplied values.",
            request_id="test-s3",
        )

    async def test_schema_is_forwarded(self):
        with patch.object(
            adapter,
            "call_combiner_subtask_outputs",
            new_callable=AsyncMock,
        ) as call:
            call.return_value = self.response()

            result = await self.run_candidate()

            call.assert_awaited_once()
            self.assertEqual(
                call.await_args.kwargs["result_schema"],
                self.schema,
            )

        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["result"], [86.4, 20.0])

    async def test_absent_schema_is_not_forwarded(self):
        self.node.pop("result_schema")

        with patch.object(
            adapter,
            "call_combiner_subtask_outputs",
            new_callable=AsyncMock,
        ) as call:
            call.return_value = self.response()

            await self.run_candidate()

            call.assert_awaited_once()
            self.assertNotIn("result_schema", call.await_args.kwargs)

    async def test_failed_response_preserves_execution_accounting(self):
        with patch.object(
            adapter,
            "call_combiner_subtask_outputs",
            new_callable=AsyncMock,
        ) as call:
            call.return_value = self.response(failed=True)

            result = await self.run_candidate()

            call.assert_awaited_once()

        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["result"])
        self.assertEqual(len(result["executions"]), 1)
        self.assertEqual(result["executions"][0]["status"], "failed")
        self.assertEqual(result["executions"][0]["node_id"], "s3")
        self.assertEqual(
            result["executions"][0]["candidate_request_id"],
            "test-s3",
        )
        self.assertEqual(result["error"], "Schema rejected result.")


if __name__ == "__main__":
    unittest.main()