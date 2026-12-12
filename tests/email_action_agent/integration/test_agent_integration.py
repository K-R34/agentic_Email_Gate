from pathlib import Path
from dataclasses import replace
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from server import CASES_DB, app

from email_action_agent.application.agent import EmailActionAgent
from email_action_agent.infrastructure.email_parser import parse_email
from email_action_agent.errors import AgentError, ApiError, TransportError
from email_action_agent.infrastructure.mock_client import MockApiClient
from email_action_agent.infrastructure.state_store import StateStore
from tests.support import FlaskTestTransport


ROOT = Path(__file__).resolve().parents[3]


class AgentIntegrationTests(unittest.TestCase):
    def setUp(self):
        CASES_DB[123]["fees"] = 100000
        CASES_DB[456]["fees"] = 10000
        self.client = MockApiClient(transport=FlaskTestTransport(app))
        self.agent = EmailActionAgent(self.client)

    def test_processes_initial_request_agent_reply_and_correction(self):
        with patch("server.random.random", return_value=0.9):
            initial = self.agent.process_file(ROOT / "emails" / "1.txt")
            model_message = self.agent.process_file(ROOT / "emails" / "2.txt")
            correction = self.agent.process_file(ROOT / "emails" / "3.txt")

        self.assertEqual(initial.status, "succeeded")
        self.assertEqual(model_message.status, "context_recorded")
        self.assertEqual(correction.status, "succeeded")
        self.assertEqual(CASES_DB[123]["fees"], 100000)
        self.assertEqual(CASES_DB[456]["fees"], 8000)
        self.assertEqual(
            self.agent.history[0].text,
            "discount case 123 by 20%",
        )
        self.assertEqual(
            self.agent.history[-2].text,
            "actually I meant discount case 456 by 20%",
        )

    def test_final_message_failure_is_retried_without_repeating_fee_changes(self):
        class FlakyFinalMessageTransport(FlaskTestTransport):
            final_requests = 0
            fee_changes = 0

            def post_json(self, url, payload, timeout, headers=None):
                if url.endswith("/function/change_case_fees"):
                    self.fee_changes += 1
                if url.endswith("/chat") and "function_results" in payload:
                    self.final_requests += 1
                    if self.final_requests < 3:
                        return {"function_calls": [], "response": "I couldn't process that request."}
                return super().post_json(url, payload, timeout)

        transport = FlakyFinalMessageTransport(app)
        agent = EmailActionAgent(MockApiClient(transport=transport))
        with patch("server.random.random", return_value=0.9):
            outcome = agent.process_file(ROOT / "emails" / "1.txt")

        self.assertEqual(outcome.status, "succeeded")
        self.assertEqual(transport.final_requests, 3)
        self.assertEqual(transport.fee_changes, 1)
        self.assertEqual(CASES_DB[123]["fees"], 80000)
        self.assertIn("I have discounted", outcome.model_response)

    def test_independent_calls_run_concurrently_through_agent(self):
        barrier = Barrier(2, timeout=3)

        class MultiCallTransport:
            def post_json(self, url, payload, timeout, headers=None):
                if timeout <= 0:
                    raise ValueError("timeout must be positive")
                if url.endswith("/chat"):
                    if "function_results" in payload:
                        return {"function_calls": [], "response": "Done"}
                    return {
                        "function_calls": [
                            {"function": "change_case_fees", "params": {"id": 456, "percentage": 0.9}},
                            {"function": "change_case_fees", "params": {"id": 123, "percentage": 0.8}},
                        ],
                        "response": "",
                    }
                barrier.wait()
                case = CASES_DB[payload["id"]]
                case["fees"] = int(case["fees"] * payload["percentage"])
                return dict(case)

        message = replace(
            parse_email(ROOT / "emails" / "1.txt"),
            body="discount case 123 by 20% and discount case 456 by 10%",
        )
        agent = EmailActionAgent(MockApiClient(transport=MultiCallTransport()))
        with patch("email_action_agent.application.agent.parse_email", return_value=message):
            result = agent.process_file(ROOT / "emails" / "1.txt")
        self.assertEqual(result.status, "succeeded")
        self.assertEqual([item.call.params["id"] for item in result.tool_results], [456, 123])
        self.assertIn("Case ID 123", result.reply)
        self.assertIn("Case ID 456", result.reply)
        self.assertEqual(CASES_DB[123]["fees"], 80000)
        self.assertEqual(CASES_DB[456]["fees"], 9000)

    def test_correction_reports_unknown_after_mutation_response_is_lost(self):
        class LostResponseTransport(FlaskTestTransport):
            target_id: int | None = None

            def post_json(self, url, payload, timeout, headers=None):
                result = super().post_json(url, payload, timeout, headers)
                if url.endswith("/function/change_case_fees") and payload["id"] == self.target_id:
                    raise TransportError("connection lost after mutation")
                return result

        for target in (123, 456):
            with self.subTest(target=target):
                CASES_DB[123]["fees"] = 100000
                CASES_DB[456]["fees"] = 10000
                transport = LostResponseTransport(app)
                agent = EmailActionAgent(MockApiClient(transport=transport))
                with patch("server.random.random", return_value=0.9):
                    self.assertEqual(agent.process_file(ROOT / "emails" / "1.txt").status, "succeeded")
                    transport.target_id = target
                    result = agent.process_file(ROOT / "emails" / "3.txt")
                self.assertIn("unknown outcome", result.reply)
                self.assertNotIn("No correction was applied", result.reply)
                self.assertEqual(CASES_DB[123]["fees"], 100000)
                if target == 123:
                    self.assertEqual(result.status, "unknown")
                    self.assertIn("not attempted", result.reply)
                    self.assertEqual(CASES_DB[456]["fees"], 10000)
                else:
                    self.assertEqual(result.status, "partial_success")
                    self.assertEqual(CASES_DB[456]["fees"], 8000)

    def test_server_error_after_mutation_has_unknown_outcome(self):
        class ServerErrorTransport(FlaskTestTransport):
            def post_json(self, url, payload, timeout, headers=None):
                result = super().post_json(url, payload, timeout, headers)
                if url.endswith("/function/change_case_fees"):
                    raise ApiError(500, "server error after mutation")
                return result

        agent = EmailActionAgent(MockApiClient(transport=ServerErrorTransport(app)))
        with patch("server.random.random", return_value=0.9):
            outcome = agent.process_file(ROOT / "emails" / "1.txt")
        self.assertEqual(outcome.status, "unknown")
        self.assertIn("outcome is unknown", outcome.reply)
        self.assertEqual(CASES_DB[123]["fees"], 80000)

    def test_rejects_conditional_hallucination_without_mutation(self):
        with patch("server.random.random", return_value=0.9):
            self.agent.process_file(ROOT / "emails" / "1.txt")
            self.agent.process_file(ROOT / "emails" / "2.txt")

        with patch("server.random.random", side_effect=[0.9, 0.0]):
            correction = self.agent.process_file(ROOT / "emails" / "3.txt")

        self.assertEqual(correction.status, "rejected")
        self.assertEqual(CASES_DB[123]["fees"], 80000)
        self.assertEqual(CASES_DB[456]["fees"], 10000)

    def test_empty_call_retry_is_exercised_by_initial_email(self):
        with patch(
            "server.random.random",
            side_effect=[0.0, 0.9, 0.9, 0.9],
        ):
            outcome = self.agent.process_file(ROOT / "emails" / "1.txt")

        self.assertEqual(outcome.status, "succeeded")
        self.assertEqual(CASES_DB[123]["fees"], 80000)

    def test_standalone_correction_uses_confirmed_state_and_quoted_thread(self):
        snapshot = lambda: ("instance-1", {i: case["fees"] for i, case in CASES_DB.items()})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            with patch("server.random.random", return_value=0.9):
                first = EmailActionAgent(self.client, state_store=StateStore(path, snapshot))
                initial = first.process_file(ROOT / "emails" / "1.txt")
                second = EmailActionAgent(self.client, state_store=StateStore(path, snapshot))
                correction = second.process_file(ROOT / "emails" / "3.txt")
            self.assertEqual(initial.status, "succeeded")
            self.assertEqual(correction.status, "succeeded")
            self.assertEqual(second.history[0].text, "discount case 123 by 20%")
            self.assertEqual(CASES_DB[123]["fees"], 100000)
            self.assertEqual(CASES_DB[456]["fees"], 8000)

    def test_saved_state_cannot_be_used_after_mock_restart(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            first_snapshot = lambda: ("instance-1", {i: case["fees"] for i, case in CASES_DB.items()})
            with patch("server.random.random", return_value=0.9):
                agent = EmailActionAgent(self.client, state_store=StateStore(path, first_snapshot))
                agent.process_file(ROOT / "emails" / "1.txt")
            CASES_DB[123]["fees"] = 100000
            restarted = lambda: ("instance-2", {i: case["fees"] for i, case in CASES_DB.items()})
            with self.assertRaises(AgentError):
                StateStore(path, restarted)
            self.assertEqual(CASES_DB[123]["fees"], 100000)

    def test_standalone_correction_does_not_trust_quoted_claims(self):
        with patch("server.random.random", return_value=0.9):
            outcome = self.agent.process_file(ROOT / "emails" / "3.txt")
        self.assertEqual(outcome.status, "rejected")
        self.assertEqual(CASES_DB[123]["fees"], 100000)
        self.assertEqual(CASES_DB[456]["fees"], 10000)

    def test_refuses_saved_state_if_case_fees_change(self):
        snapshot = lambda: ("instance-1", {i: case["fees"] for i, case in CASES_DB.items()})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite"
            with patch("server.random.random", return_value=0.9):
                agent = EmailActionAgent(self.client, state_store=StateStore(path, snapshot))
                agent.process_file(ROOT / "emails" / "1.txt")
            CASES_DB[123]["fees"] = 70000
            with self.assertRaises(AgentError):
                StateStore(path, snapshot)
            self.assertEqual(CASES_DB[123]["fees"], 70000)

    def test_refuses_unrelated_thread_and_duplicate_message(self):
        snapshot = lambda: ("instance-1", {i: case["fees"] for i, case in CASES_DB.items()})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite"
            with patch("server.random.random", return_value=0.9):
                agent = EmailActionAgent(self.client, state_store=StateStore(path, snapshot))
                agent.process_file(ROOT / "emails" / "1.txt")
                duplicate = EmailActionAgent(self.client, state_store=StateStore(path, snapshot))
                self.assertEqual(
                    duplicate.process_file(ROOT / "emails" / "1.txt").status,
                    "unsupported_request",
                )
                unrelated = replace(
                    parse_email(ROOT / "emails" / "3.txt"),
                    references=(),
                    in_reply_to="<unrelated>",
                )
                another = EmailActionAgent(self.client, state_store=StateStore(path, snapshot))
                with patch("email_action_agent.application.agent.parse_email", return_value=unrelated):
                    result = another.process_file(ROOT / "emails" / "3.txt")
                self.assertEqual(result.status, "rejected")
            self.assertEqual(CASES_DB[123]["fees"], 80000)
            self.assertEqual(CASES_DB[456]["fees"], 10000)

    def test_unresolved_operation_blocks_reuse_of_saved_state(self):
        snapshot = lambda: ("instance-1", {i: case["fees"] for i, case in CASES_DB.items()})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite"
            store = StateStore(path, snapshot)
            store.begin()
            with self.assertRaises(AgentError):
                StateStore(path, snapshot)


if __name__ == "__main__":
    unittest.main()
