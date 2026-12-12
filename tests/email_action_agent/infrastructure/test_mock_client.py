"""Tests for the mock API client."""

import unittest

from email_action_agent.domain.models import ConversationTurn
from email_action_agent.infrastructure.mock_client import MockApiClient


class EmptyThenSuccessTransport:
    def __init__(self):
        self.calls = 0
        self.requests = []

    def post_json(self, url, payload, timeout, headers=None):
        self.calls += 1
        self.requests.append((url, payload, timeout))
        if self.calls == 1:
            return {"function_calls": [], "response": ""}
        return {
            "function_calls": [
                {
                    "function": "change_case_fees",
                    "params": {"id": 123, "percentage": 0.8},
                }
            ],
            "response": "",
        }


class MockClientTests(unittest.TestCase):
    def test_retries_empty_chat_response(self):
        transport = EmptyThenSuccessTransport()
        client = MockApiClient(transport=transport, max_chat_attempts=2)
        reply = client.chat(
            [ConversationTurn("user", "discount case 123 by 20%")],
            prompt="discount case 123 by 20%",
        )
        self.assertEqual(transport.calls, 2)
        self.assertEqual(len(reply.function_calls), 1)
        self.assertEqual(
            transport.requests[-1][1]["prompt"],
            "discount case 123 by 20%",
        )


if __name__ == "__main__":
    unittest.main()
