from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from server import CASES_DB, app

from email_action_agent.cli import build_parser, main
from email_action_agent.domain.models import ProcessOutcome
from email_action_agent.errors import StateError
from email_action_agent.infrastructure.bedrock_client import BedrockClient
from email_action_agent.infrastructure.mock_client import MockApiClient
from tests.support import FlaskTestTransport


ROOT = Path(__file__).resolve().parents[2]


def flask_client(**kwargs):
    return MockApiClient(transport=FlaskTestTransport(app), **kwargs)


class CliTests(unittest.TestCase):
    def setUp(self):
        CASES_DB[123]["fees"] = 100000
        CASES_DB[456]["fees"] = 10000

    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(list(args))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_parser_defaults(self):
        args = build_parser().parse_args(["--email", "a.txt"])

        self.assertEqual(args.base_url, "http://localhost:5000")
        self.assertEqual(args.timeout, 5.0)
        self.assertEqual(args.max_chat_attempts, 3)
        self.assertIsNone(args.state_file)

    def test_email_argument_is_required(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            build_parser().parse_args([])

        self.assertEqual(raised.exception.code, 2)

    def test_processes_emails_and_prints_json_outcomes(self):
        emails = [str(ROOT / "emails" / name) for name in ("1.txt", "2.txt", "3.txt")]

        with patch("email_action_agent.cli.MockApiClient", flask_client), \
                patch("server.random.random", return_value=0.9):
            code, stdout, _ = self.run_cli("--email", *emails)

        self.assertEqual(code, 0)
        outcomes = json.loads(stdout)
        self.assertEqual(
            [outcome["status"] for outcome in outcomes],
            ["succeeded", "context_recorded", "succeeded"],
        )
        self.assertEqual(CASES_DB[456]["fees"], 8000)

    def test_dry_run_trace_file_and_exit_code(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory, \
                patch("email_action_agent.cli.MockApiClient", flask_client), \
                patch("server.random.random", return_value=0.9):
            trace_path = Path(directory) / "trace.jsonl"
            code, stdout, _ = self.run_cli(
                "--email", str(ROOT / "emails" / "1.txt"),
                "--dry-run", "--trace-file", str(trace_path),
            )
            lines = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]

        outcome = json.loads(stdout)[0]
        self.assertEqual(code, 1)
        self.assertEqual(outcome["status"], "dry_run")
        self.assertEqual(CASES_DB[123]["fees"], 100000)
        self.assertEqual(outcome["run_id"], lines[0]["run_id"])
        self.assertEqual(lines[-1]["event"], "metrics_summary")

    def test_unlisted_sender_is_denied_and_kill_switch_file_stops_actions(self):
        from tempfile import TemporaryDirectory

        email = str(ROOT / "emails" / "1.txt")
        with patch("email_action_agent.cli.MockApiClient", flask_client), \
                patch("server.random.random", return_value=0.9):
            _, stdout, _ = self.run_cli("--email", email, "--allowed-sender", "other@example.com")
            self.assertEqual(json.loads(stdout)[0]["status"], "denied")
            with TemporaryDirectory() as directory:
                switch = Path(directory) / "stop"
                switch.write_text("", encoding="utf-8")
                _, stdout, _ = self.run_cli("--email", email, "--kill-switch-file", str(switch))
            self.assertEqual(json.loads(stdout)[0]["status"], "denied")
        self.assertEqual(CASES_DB[123]["fees"], 100000)

    def test_unreadable_email_is_reported_as_an_error_outcome(self):
        missing = str(ROOT / "emails" / "missing.txt")

        with patch("email_action_agent.cli.MockApiClient", flask_client):
            code, stdout, stderr = self.run_cli("--email", missing)

        self.assertEqual(code, 1)
        outcome = json.loads(stdout)[0]
        self.assertEqual(outcome["status"], "error")
        self.assertIn("EmailParseError", outcome["error"])
        self.assertIn("Error: Unable to read email file", stderr)

    def test_a_recoverable_failure_does_not_lose_or_block_other_emails(self):
        emails = [str(ROOT / "emails" / name) for name in ("2.txt", "missing.txt", "1.txt")]

        with patch("email_action_agent.cli.MockApiClient", flask_client), \
                patch("server.random.random", return_value=0.9):
            code, stdout, _ = self.run_cli("--email", *emails)

        self.assertEqual(code, 1)
        self.assertEqual(
            [outcome["status"] for outcome in json.loads(stdout)],
            ["context_recorded", "error", "succeeded"],
        )
        self.assertEqual(CASES_DB[123]["fees"], 80000)

    def run_with_agent_that_fails(self, error):
        """Second email raises ``error``; the first and third would succeed."""
        outcome = ProcessOutcome("first.txt", "user", "succeeded", "done")

        class FakeAgent:
            seen: list[str] = []

            def __init__(self, *args, **kwargs):
                pass

            def process_file(self, path):
                FakeAgent.seen.append(Path(path).name)
                if Path(path).name == "second.txt":
                    raise error
                return outcome

        FakeAgent.seen = []
        with patch("email_action_agent.cli.MockApiClient", flask_client), \
                patch("email_action_agent.cli.EmailActionAgent", FakeAgent):
            result = self.run_cli("--email", "first.txt", "second.txt", "third.txt")
        return result, FakeAgent.seen

    def test_state_errors_stop_the_run_but_keep_finished_outcomes(self):
        (code, stdout, stderr), seen = self.run_with_agent_that_fails(StateError("ledger pending"))

        self.assertEqual(code, 1)
        self.assertEqual(seen, ["first.txt", "second.txt"])
        self.assertEqual([item["status"] for item in json.loads(stdout)], ["succeeded"])
        self.assertIn("Error: ledger pending", stderr)

    def test_unexpected_errors_stop_the_run_without_a_traceback(self):
        (code, stdout, stderr), seen = self.run_with_agent_that_fails(RuntimeError("boom"))

        self.assertEqual(code, 1)
        self.assertEqual(seen, ["first.txt", "second.txt"])
        self.assertEqual([item["status"] for item in json.loads(stdout)], ["succeeded"])
        self.assertIn("unexpected RuntimeError: boom", stderr)
        self.assertNotIn("Traceback", stderr)

    def test_bad_bedrock_credentials_stop_after_one_call(self):
        class NoCredentialsError(Exception):
            pass

        class Runtime:
            calls = 0

            def converse(self, **kwargs):
                Runtime.calls += 1
                raise NoCredentialsError("Unable to locate credentials")

        Runtime.calls = 0
        email = str(ROOT / "emails" / "1.txt")
        with patch("email_action_agent.cli.MockApiClient", flask_client), \
                patch("email_action_agent.cli.BedrockClient", lambda *a, **k: BedrockClient("m", runtime=Runtime())):
            code, stdout, stderr = self.run_cli(
                "--llm", "bedrock", "--bedrock-model-id", "m", "--email", email, email, email
            )

        self.assertEqual(code, 1)
        self.assertEqual(Runtime.calls, 1)
        self.assertEqual(stdout, "")
        self.assertIn("Bedrock access failed", stderr)


if __name__ == "__main__":
    unittest.main()
