from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

from email_action_agent.application.agent import EmailActionAgent
from email_action_agent.application.gateway import GatewayPolicy, ToolGateway
from email_action_agent.errors import AuthorizationError
from email_action_agent.infrastructure.email_parser import parse_email
from email_action_agent.infrastructure.executor import ToolExecutor
from email_action_agent.infrastructure.mock_client import MockApiClient
from email_action_agent.domain.models import ConversationTurn, FunctionCall
from tests.support import ScriptedTransport, model_calls


ROOT = Path(__file__).resolve().parents[3]
DONE = {"function_calls": [], "response": "Done"}


def call(case_id, multiplier):
    return FunctionCall("change_case_fees", {"id": case_id, "percentage": multiplier})


def run_with_policy(transport, policy, text="discount case 123 by 20%", **message_fields):
    client = MockApiClient(transport=transport)
    gateway = ToolGateway(ToolExecutor(client), policy)
    message = replace(parse_email(ROOT / "emails" / "1.txt"), body=text, **message_fields)
    agent = EmailActionAgent(client, gateway=gateway)
    with patch("email_action_agent.application.agent.parse_email", return_value=message):
        return agent.process_file(ROOT / "emails" / "1.txt")


class GatewayTests(unittest.TestCase):
    def gateway(self, **policy):
        client = MockApiClient(transport=ScriptedTransport([]))
        return ToolGateway(ToolExecutor(client), GatewayPolicy(**policy))

    def test_sender_allowlist_matches_the_address_not_the_display_name(self):
        gateway = self.gateway(allowed_senders=frozenset({"jon@example.com"}))
        gateway.authorize([call(123, 0.8)], "Jon Doe <JON@example.com>")
        for sender in ("Jon Doe <mallory@example.org>", "jon@example.com.evil.test", ""):
            with self.subTest(sender=sender), self.assertRaises(AuthorizationError):
                gateway.authorize([call(123, 0.8)], sender)

    def test_enforces_tool_permissions_and_call_budget(self):
        gateway = self.gateway(allowed_tools=frozenset({"other_tool"}))
        with self.assertRaises(AuthorizationError):
            gateway.authorize([call(123, 0.8)], "jon@example.com")
        gateway = self.gateway(max_calls_per_message=2)
        gateway.authorize([call(123, 0.8)], "jon@example.com", already_executed=1)
        with self.assertRaises(AuthorizationError):
            gateway.authorize([call(456, 0.8)], "jon@example.com", already_executed=2)

    def test_kill_switch_is_checked_on_every_authorization(self):
        active = []
        gateway = self.gateway(kill_switch=lambda: bool(active))
        gateway.authorize([call(123, 0.8)], "jon@example.com")
        active.append(True)
        with self.assertRaises(AuthorizationError):
            gateway.authorize([call(123, 0.8)], "jon@example.com")

    def test_unknown_tool_is_refused_by_the_registry(self):
        with self.assertRaises(Exception):
            self.gateway().authorize([FunctionCall("delete_case", {})], "jon@example.com")


class GatewayThroughAgentTests(unittest.TestCase):
    def test_deep_discount_needs_approval_and_nothing_runs(self):
        transport = ScriptedTransport([model_calls((123, 0.4))])
        outcome = run_with_policy(transport, GatewayPolicy(), text="discount case 123 by 60%")
        self.assertEqual(outcome.status, "needs_approval")
        self.assertEqual(len(outcome.approval_keys), 1)
        self.assertIn(outcome.approval_keys[0], outcome.reply)
        self.assertEqual(transport.tool_calls, [])

    def test_approval_is_bound_to_the_exact_message_and_parameters(self):
        first = run_with_policy(
            ScriptedTransport([model_calls((123, 0.4))]), GatewayPolicy(), text="discount case 123 by 60%"
        )
        key = first.approval_keys[0]

        approved = ScriptedTransport([model_calls((123, 0.4)), DONE])
        outcome = run_with_policy(
            approved,
            GatewayPolicy(approved_operations=frozenset({key})),
            text="discount case 123 by 60%",
        )
        self.assertEqual(outcome.status, "succeeded")
        self.assertEqual(approved.cases[123]["fees"], 40000)

        for text, calls in (
            ("discount case 123 by 70%", model_calls((123, 0.3))),
            ("discount case 456 by 60%", model_calls((456, 0.4))),
        ):
            with self.subTest(text=text):
                other = ScriptedTransport([calls])
                result = run_with_policy(
                    other, GatewayPolicy(approved_operations=frozenset({key})), text=text
                )
                self.assertEqual(result.status, "needs_approval")
                self.assertEqual(other.tool_calls, [])
        different_message = ScriptedTransport([model_calls((123, 0.4))])
        result = run_with_policy(
            different_message,
            GatewayPolicy(approved_operations=frozenset({key})),
            text="discount case 123 by 60%",
            message_id="<another-message>",
        )
        self.assertEqual(result.status, "needs_approval")

    def test_threshold_can_be_disabled_or_raised(self):
        for policy in (
            GatewayPolicy(approval_threshold_percent=None),
            GatewayPolicy(approval_threshold_percent=60.0),
        ):
            transport = ScriptedTransport([model_calls((123, 0.4)), DONE])
            outcome = run_with_policy(transport, policy, text="discount case 123 by 60%")
            self.assertEqual(outcome.status, "succeeded")

    def test_email_without_a_stated_instruction_asks_for_clarification(self):
        transport = ScriptedTransport([])
        outcome = run_with_policy(transport, GatewayPolicy(), text="please help with my case")
        self.assertEqual(outcome.status, "needs_clarification")
        self.assertIn("Please restate", outcome.reply)
        self.assertEqual(transport.chat_payloads, [])

    def test_ambiguous_correction_asks_which_discount_to_undo(self):
        client = MockApiClient(transport=ScriptedTransport([model_calls((123, 1.25), (456, 0.8))]))
        agent = EmailActionAgent(client)
        agent.active_discounts = {123: 0.8, 789: 0.9}
        agent.confirmed_actions = {
            case_id: {
                "message_id": "<first>",
                "sender": "jon@example.com",
                "text": "discount case 123 by 20%",
            }
            for case_id in (123, 789)
        }
        agent.history.append(ConversationTurn("user", "discount case 123 by 20%"))
        message = replace(
            parse_email(ROOT / "emails" / "3.txt"),
            sender="jon@example.com",
            references=("<first>",),
            in_reply_to="<first>",
        )
        with patch("email_action_agent.application.agent.parse_email", return_value=message):
            outcome = agent.process_file(ROOT / "emails" / "3.txt")
        self.assertEqual(outcome.status, "needs_clarification")
        self.assertIn("cases 123, 789", outcome.reply)
        self.assertEqual(client.transport.tool_calls, [])

    def test_unauthorized_sender_never_reaches_the_tool_endpoint(self):
        transport = ScriptedTransport([model_calls((123, 0.8))])
        outcome = run_with_policy(
            transport, GatewayPolicy(allowed_senders=frozenset({"someone@else.test"}))
        )
        self.assertEqual(outcome.status, "denied")
        self.assertIn("not permitted", outcome.reply)
        self.assertEqual(transport.tool_calls, [])

    def test_kill_switch_stops_the_run_before_execution(self):
        transport = ScriptedTransport([model_calls((123, 0.8))])
        outcome = run_with_policy(transport, GatewayPolicy(kill_switch=lambda: True))
        self.assertEqual(outcome.status, "denied")
        self.assertEqual(transport.tool_calls, [])

    def test_kill_switch_flipped_mid_run_stops_later_steps(self):
        active = []
        transport = ScriptedTransport([model_calls((123, 0.8)), model_calls((456, 0.9))])
        original = transport.post_json

        def post_json(url, payload, timeout, headers=None):
            result = original(url, payload, timeout, headers)
            if not url.endswith("/chat"):
                active.append(True)
            return result

        transport.post_json = post_json
        outcome = run_with_policy(
            transport,
            GatewayPolicy(kill_switch=lambda: bool(active)),
            text="discount case 123 by 20% and discount case 456 by 10%",
        )
        self.assertEqual(len(transport.tool_calls), 1)
        self.assertIn("kill switch", outcome.reply)

    def test_dry_run_validates_but_does_not_execute(self):
        transport = ScriptedTransport([model_calls((123, 0.8))])
        outcome = run_with_policy(transport, GatewayPolicy(dry_run=True))
        self.assertEqual(outcome.status, "dry_run")
        self.assertIn("change_case_fees(id=123, percentage=0.8)", outcome.reply)
        self.assertEqual(transport.tool_calls, [])
        self.assertEqual(transport.cases[123]["fees"], 100000)

    def test_dry_run_still_rejects_invalid_calls(self):
        transport = ScriptedTransport([model_calls((123, 0.5)), DONE])
        outcome = run_with_policy(transport, GatewayPolicy(dry_run=True))
        self.assertEqual(outcome.status, "rejected")


if __name__ == "__main__":
    unittest.main()
