from dataclasses import replace
import unittest
from unittest.mock import patch

from email_action_agent.application.agent import EmailActionAgent
from email_action_agent.domain.models import (
    ChatReply,
    FunctionCall,
    ToolResult,
)
from email_action_agent.errors import ModelAccessError, TransportError
from email_action_agent.infrastructure.email_parser import parse_email
from tests.email_action_agent.application.test_agent_loop import ROOT


class FakeLlm:
    def __init__(self):
        self.replies = [
            ChatReply((FunctionCall("change_case_fees", {"id": 123, "percentage": 0.8}),), ""),
            ChatReply((), "Done"),
        ]

    def chat(self, content, *, prompt=None, function_results=None):
        return self.replies.pop(0)


class FakeGateway:
    dry_run = False

    def __init__(self):
        self.authorized = []
        self.executed = []

    def authorize(self, calls, sender, already_executed=0, message_id=""):
        self.authorized.append((tuple(calls), sender))

    def execute(self, calls, *, sequential=False):
        self.executed.extend(calls)
        return tuple(
            ToolResult(call, data={"id": call.params["id"], "name": "Fake", "fees": 80000})
            for call in calls
        )


class FakeNotifier:
    def __init__(self, fail=False):
        self.fail = fail
        self.sent = []

    def send(self, outcome):
        if self.fail:
            raise RuntimeError("smtp down")
        self.sent.append(outcome)


def run(agent):
    message = replace(parse_email(ROOT / "emails" / "1.txt"), body="discount case 123 by 20%")
    with patch("email_action_agent.application.agent.parse_email", return_value=message):
        return agent.process_file(ROOT / "emails" / "1.txt")


class PortsTests(unittest.TestCase):
    def test_agent_runs_against_fake_model_gateway_and_notifier(self):
        gateway, notifier = FakeGateway(), FakeNotifier()
        agent = EmailActionAgent(FakeLlm(), gateway=gateway, notifier=notifier)
        outcome = run(agent)
        self.assertEqual(outcome.status, "succeeded")
        self.assertEqual(len(gateway.authorized), 1)
        self.assertEqual(gateway.authorized[0][1], "Jon Doe <jon@example.com>")
        self.assertEqual(len(gateway.executed), 1)
        self.assertEqual(notifier.sent, [outcome])

    def test_first_model_call_failure_becomes_a_failed_outcome(self):
        class DownLlm:
            def chat(self, content, *, prompt=None, function_results=None):
                raise TransportError("Bedrock request failed: timeout")

        gateway = FakeGateway()
        agent = EmailActionAgent(DownLlm(), gateway=gateway)
        outcome = run(agent)
        self.assertEqual(outcome.status, "failed")
        self.assertIn("language model was unavailable", outcome.reply)
        self.assertEqual(gateway.executed, [])
        self.assertEqual(agent.trace.summary()["model_errors"], 1)

    def test_model_access_error_is_not_turned_into_an_outcome(self):
        class NoAccessLlm:
            def chat(self, content, *, prompt=None, function_results=None):
                raise ModelAccessError("Bedrock access failed")

        with self.assertRaises(ModelAccessError):
            run(EmailActionAgent(NoAccessLlm(), gateway=FakeGateway()))

    def test_notifier_failure_does_not_hide_the_outcome(self):
        agent = EmailActionAgent(FakeLlm(), gateway=FakeGateway(), notifier=FakeNotifier(fail=True))
        outcome = run(agent)
        self.assertEqual(outcome.status, "succeeded")
        self.assertEqual(agent.trace.summary()["notify_failed"], 1)


if __name__ == "__main__":
    unittest.main()
