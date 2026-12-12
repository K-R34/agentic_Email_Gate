from threading import Barrier
import unittest

from email_action_agent.application.responses import compose_action_reply, compose_independent_replies
from email_action_agent.domain.models import FunctionCall, ToolResult
from email_action_agent.domain.policy import extract_requests, intent_for
from email_action_agent.errors import ApiError, TransportError
from email_action_agent.infrastructure.executor import ToolExecutor


def call(case_id, multiplier):
    return FunctionCall(
        "change_case_fees",
        {"id": case_id, "percentage": multiplier},
    )


class FakeToolClient:
    def __init__(self, outcomes: list[dict[str, object] | Exception]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[FunctionCall] = []

    def execute_tool(self, function_call: FunctionCall) -> dict[str, object]:
        self.calls.append(function_call)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class ExecutorTests(unittest.TestCase):
    def test_retries_mock_gateway_timeout_then_succeeds(self):
        client = FakeToolClient(
            [
                ApiError(504, "Gateway timeout"),
                {"id": 123, "name": "Project Important", "fees": 80000},
            ]
        )
        result = ToolExecutor(client, max_504_retries=1).execute([call(123, 0.8)])
        self.assertTrue(result[0].succeeded)
        self.assertEqual(len(client.calls), 2)

    def test_does_not_retry_ambiguous_transport_error(self):
        client = FakeToolClient([TransportError("connection lost")])
        result = ToolExecutor(client, max_504_retries=2).execute([call(123, 0.8)])
        self.assertFalse(result[0].succeeded)
        self.assertTrue(result[0].outcome_unknown)
        self.assertEqual(len(client.calls), 1)

    def test_correction_reports_unknown_when_reversal_response_is_lost(self):
        client = FakeToolClient([TransportError("connection lost")])
        results = ToolExecutor(client).execute(
            [call(123, 1.25), call(456, 0.8)], sequential=True
        )
        status, reply = compose_action_reply(
            intent_for(456, 20, is_correction=True),
            results,
        )
        self.assertEqual(status, "unknown")
        self.assertIn("unknown outcome", reply)
        self.assertIn("not attempted", reply)
        self.assertNotIn("No correction was applied", reply)

    def test_independent_results_report_partial_and_unknown_outcomes(self):
        intents = extract_requests(
            "discount case 123 by 20% and discount case 456 by 10%"
        )
        success = ToolResult(
            call(123, 0.8), data={"id": 123, "name": "Project Important", "fees": 80000}
        )
        for error, unknown, expected in (
            ("case not found", False, "partial_success"),
            ("connection lost", True, "unknown"),
        ):
            with self.subTest(unknown=unknown):
                failed = ToolResult(call(456, 0.9), error=error, outcome_unknown=unknown)
                status, reply = compose_independent_replies(intents, (failed, success))
                self.assertEqual(status, expected)
                self.assertIn("case 456", reply)
                self.assertIn("Case ID 123", reply)
                if unknown:
                    self.assertIn("outcome is unknown", reply)
                    self.assertIn("Do not retry", reply)

    def test_runs_independent_calls_concurrently_and_preserves_order(self):
        barrier = Barrier(2, timeout=1)

        class ConcurrentClient:
            def execute_tool(self, function_call: FunctionCall) -> dict[str, object]:
                barrier.wait()
                case_id = function_call.params["id"]
                return {"id": case_id, "name": f"Case {case_id}", "fees": case_id * 100}

        results = ToolExecutor(ConcurrentClient(), max_workers=2).execute(
            [call(123, 0.8), call(456, 0.8)]
        )
        first_data = results[0].data
        second_data = results[1].data
        assert first_data is not None
        assert second_data is not None
        self.assertEqual([first_data["id"], second_data["id"]], [123, 456])

    def test_sequential_correction_stops_and_reports_partial_success(self):
        client = FakeToolClient(
            [
                {"id": 123, "name": "Project Important", "fees": 100000},
                ApiError(404, "Case 456 not found"),
            ]
        )
        results = ToolExecutor(client).execute(
            [call(123, 1.25), call(456, 0.8)], sequential=True
        )
        status, reply = compose_action_reply(
            intent_for(456, 20, is_correction=True),
            results,
        )
        self.assertEqual(status, "partial_success")
        self.assertIn("Partial success", reply)
        self.assertIn("requested state was not reached", reply)

    def test_sequential_correction_does_not_run_second_call_after_failure(self):
        client = FakeToolClient([ApiError(504, "Gateway timeout")])
        results = ToolExecutor(client, max_504_retries=0).execute(
            [call(123, 1.25), call(456, 0.8)], sequential=True
        )
        self.assertEqual(len(client.calls), 1)
        self.assertTrue(results[1].skipped)


if __name__ == "__main__":
    unittest.main()
