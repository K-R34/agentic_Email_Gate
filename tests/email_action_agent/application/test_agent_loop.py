from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

from email_action_agent.application.agent import EmailActionAgent
from email_action_agent.errors import ApiError
from email_action_agent.infrastructure.email_parser import parse_email
from email_action_agent.infrastructure.mock_client import MockApiClient
from tests.support import ScriptedTransport, model_calls


ROOT = Path(__file__).resolve().parents[3]
DONE = {"function_calls": [], "response": "Done"}


def run_email(transport, text, **agent_options):
    message = replace(parse_email(ROOT / "emails" / "1.txt"), body=text)
    agent = EmailActionAgent(MockApiClient(transport=transport), **agent_options)
    with patch("email_action_agent.application.agent.parse_email", return_value=message):
        return agent.process_file(ROOT / "emails" / "1.txt")


class AgentLoopTests(unittest.TestCase):
    def test_free_form_wording_is_interpreted_by_the_model(self):
        transport = ScriptedTransport([model_calls((123, 0.8)), DONE])
        outcome = run_email(transport, "Hi, could you please take 20% off case 123? Thanks")
        self.assertEqual(outcome.status, "succeeded")
        self.assertEqual(transport.tool_calls, [{"id": 123, "percentage": 0.8}])

    def test_model_can_request_the_remaining_instruction_after_seeing_results(self):
        transport = ScriptedTransport(
            [model_calls((123, 0.8)), model_calls((456, 0.9)), DONE]
        )
        outcome = run_email(
            transport, "discount case 123 by 20% and discount case 456 by 10%"
        )
        self.assertEqual(outcome.status, "succeeded")
        self.assertEqual([call["id"] for call in transport.tool_calls], [123, 456])
        # Trajectory: initial request, then one follow-up per executed step.
        self.assertEqual(len(transport.chat_payloads), 3)
        self.assertEqual(len(transport.chat_payloads[2]["function_results"]), 2)
        self.assertEqual(
            [item["call_id"] for item in transport.chat_payloads[2]["function_results"]],
            ["call-0001", "call-0002"],
        )
        self.assertEqual(
            [item.call.call_id for item in outcome.tool_results], ["call-0001", "call-0002"]
        )
        self.assertEqual(outcome.model_response, "Done")

    def test_instruction_the_model_never_requests_is_reported_not_claimed(self):
        transport = ScriptedTransport([model_calls((123, 0.8)), DONE])
        outcome = run_email(
            transport, "discount case 123 by 20% and discount case 456 by 10%"
        )
        self.assertEqual(outcome.status, "partial_success")
        self.assertIn("No change was made for case 456", outcome.reply)
        self.assertEqual(len(transport.tool_calls), 1)

    def test_step_limit_stops_further_actions(self):
        transport = ScriptedTransport([model_calls((123, 0.8)), model_calls((456, 0.9))])
        outcome = run_email(
            transport,
            "discount case 123 by 20% and discount case 456 by 10%",
            max_steps=1,
        )
        self.assertEqual(len(transport.tool_calls), 1)
        self.assertEqual(outcome.status, "partial_success")
        self.assertIn("1-step limit", outcome.reply)

    def test_repeated_call_in_a_later_step_is_ignored_not_replayed(self):
        transport = ScriptedTransport([model_calls((123, 0.8)), model_calls((123, 0.8))])
        outcome = run_email(transport, "discount case 123 by 20%")
        self.assertEqual(outcome.status, "succeeded")
        self.assertEqual(len(transport.tool_calls), 1)
        self.assertIn("rejected and ignored", outcome.reply)
        self.assertEqual(transport.cases[123]["fees"], 80000)

    def test_no_more_actions_after_a_failed_step(self):
        transport = ScriptedTransport(
            [model_calls((123, 0.8)), model_calls((456, 0.9))],
            tool_errors={123: ApiError(404, "Case 123 not found")},
        )
        outcome = run_email(
            transport, "discount case 123 by 20% and discount case 456 by 10%"
        )
        self.assertEqual(outcome.status, "failed")
        self.assertEqual(len(transport.tool_calls), 1)

    def test_invalid_max_steps_is_refused(self):
        with self.assertRaises(ValueError):
            EmailActionAgent(MockApiClient(transport=ScriptedTransport([])), max_steps=0)


if __name__ == "__main__":
    unittest.main()
