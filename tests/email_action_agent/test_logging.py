import io
import json
import logging
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from server import CASES_DB, app

from email_action_agent.application.agent import EmailActionAgent
from email_action_agent.cli import main
from email_action_agent.errors import (
    ApiError,
    EmailParseError,
    ModelAccessError,
    StateError,
    TransportError,
)
from email_action_agent.infrastructure.bedrock_client import BedrockClient
from email_action_agent.infrastructure.executor import ToolExecutor
from email_action_agent.infrastructure.mock_client import MockApiClient, UrllibJsonTransport
from email_action_agent.infrastructure.trace import TraceRecorder
from email_action_agent.domain.models import ConversationTurn, FunctionCall
from email_action_agent.logging_setup import (
    JsonFormatter,
    configure_logging,
    get_logger,
    hint_for,
    log_event,
    run_id_var,
)
from tests.support import FlaskTestTransport

ROOT = Path(__file__).resolve().parents[2]


def capture(level=logging.DEBUG):
    """Attach a JSON handler to the package logger and return (stream, cleanup)."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter(include_traceback=True))
    logger = logging.getLogger("email_action_agent")
    previous = (logger.level, logger.propagate)
    logger.addHandler(handler)
    logger.setLevel(level)

    def cleanup():
        logger.removeHandler(handler)
        logger.setLevel(previous[0])
        logger.propagate = previous[1]

    return stream, cleanup


def lines(stream):
    return [json.loads(line) for line in stream.getvalue().splitlines() if line]


class FormatterTests(unittest.TestCase):
    def setUp(self):
        self.stream, cleanup = capture()
        self.addCleanup(cleanup)
        self.logger = get_logger("test")

    def test_each_line_is_json_with_standard_fields_and_the_run_id(self):
        token = run_id_var.set("abc123")
        self.addCleanup(run_id_var.reset, token)
        log_event(self.logger, logging.INFO, "something_happened", count=3, ok=True)
        (entry,) = lines(self.stream)
        self.assertEqual(entry["event"], "something_happened")
        self.assertEqual(entry["level"], "INFO")
        self.assertEqual(entry["component"], "test")
        self.assertEqual(entry["run_id"], "abc123")
        self.assertEqual((entry["count"], entry["ok"]), (3, True))
        self.assertTrue(entry["ts"].endswith("+00:00"))

    def test_secrets_are_redacted_and_long_values_are_truncated(self):
        log_event(
            self.logger, logging.INFO, "config",
            aws_secret_access_key="AKIA-SECRET", headers={"Authorization": "Bearer x", "ok": "fine"},
            note="x" * 2000, input_tokens=12,
        )
        (entry,) = lines(self.stream)
        self.assertEqual(entry["aws_secret_access_key"], "[redacted]")
        self.assertEqual(entry["headers"], {"Authorization": "[redacted]", "ok": "fine"})
        self.assertLess(len(entry["note"]), 600)
        self.assertIn("+1500 chars", entry["note"])
        self.assertEqual(entry["input_tokens"], 12)

    def test_exceptions_are_logged_with_type_and_a_traceback_at_debug(self):
        try:
            raise RuntimeError("boom")
        except RuntimeError as exc:
            log_event(self.logger, logging.ERROR, "failed", exc=exc)
        (entry,) = lines(self.stream)
        self.assertEqual((entry["error_type"], entry["error"]), ("RuntimeError", "boom"))
        self.assertIn("Traceback", entry["traceback"])

    def test_fields_cannot_overwrite_standard_keys(self):
        log_event(self.logger, logging.INFO, "real_event", component="spoofed", level="spoofed")
        (entry,) = lines(self.stream)
        self.assertEqual((entry["event"], entry["component"], entry["level"]), ("real_event", "test", "INFO"))


class ConfigurationTests(unittest.TestCase):
    def tearDown(self):
        configure_logging("off")

    def test_logging_is_off_by_default(self):
        with patch.dict("os.environ", {}, clear=False):
            configure_logging(None)
        logger = logging.getLogger("email_action_agent")
        self.assertFalse([h for h in logger.handlers if getattr(h, "_email_action_agent_handler", False)])

    def test_file_logging_writes_json_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.log"
            configure_logging("info", path)
            log_event(get_logger("test"), logging.INFO, "hello", n=1)
            log_event(get_logger("test"), logging.DEBUG, "too_detailed")
            configure_logging("off")  # closes the file so the directory can be removed
            recorded = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([entry["event"] for entry in recorded], ["hello"])

    def test_an_unwritable_log_file_falls_back_to_stderr_without_raising(self):
        stderr = io.StringIO()
        with patch("sys.stderr", stderr):
            configure_logging("info", Path(tempfile.gettempdir()) / "no-such-dir" / "x" / "agent.log")
            log_event(get_logger("test"), logging.INFO, "still_logged")
        self.assertIn("cannot write log file", stderr.getvalue())
        self.assertIn("still_logged", stderr.getvalue())

    def test_the_level_can_come_from_the_environment_and_must_be_valid(self):
        with patch.dict("os.environ", {"EMAIL_AGENT_LOG_LEVEL": "nonsense"}):
            with self.assertRaises(ValueError):
                configure_logging(None)


class HintTests(unittest.TestCase):
    def test_common_failures_get_a_plain_language_hint(self):
        def hint(exc):
            return hint_for(exc) or ""

        self.assertIn("credentials", hint(ModelAccessError("x")))
        self.assertIn("mock server", hint(TransportError("Request failed: <urlopen error refused>")))
        self.assertIn("HTTP 503", hint(ApiError(503, "down")))
        self.assertIn("charset", hint(EmailParseError("x")))
        self.assertIn("state", hint(StateError("x")).lower())
        self.assertIsNone(hint_for(RuntimeError("unrelated")))


class ComponentLoggingTests(unittest.TestCase):
    def setUp(self):
        self.stream, cleanup = capture()
        self.addCleanup(cleanup)

    def test_trace_events_are_logged_with_a_level_that_matches_their_importance(self):
        trace = TraceRecorder()
        trace.start_run("<id>", "emails/1.txt")
        trace.emit("policy_decision", step=0, accepted=False, reason="not grounded")
        trace.emit("tool_call", step=0, tool="change_case_fees", outcome="succeeded", outcome_unknown=False)
        trace.emit("tool_call", step=1, tool="change_case_fees", outcome="failed", outcome_unknown=True)
        entries = {(e["event"], e["level"]) for e in lines(self.stream)}
        self.assertIn(("run_started", "INFO"), entries)
        self.assertIn(("policy_decision", "WARNING"), entries)
        self.assertIn(("tool_call", "INFO"), entries)
        self.assertIn(("tool_call", "ERROR"), entries)
        self.assertTrue(all(e["run_id"] == trace.run_id for e in lines(self.stream)))

    def test_an_unreachable_api_is_logged_with_host_path_and_hint_but_no_payload(self):
        with self.assertRaises(TransportError):
            UrllibJsonTransport().post_json("http://user:pw@127.0.0.1:9/chat", {"prompt": "secret words"}, 1.0)
        (entry,) = [e for e in lines(self.stream) if e["event"] == "http_unreachable"]
        self.assertEqual((entry["host"], entry["port"], entry["path"]), ("127.0.0.1", 9, "/chat"))
        self.assertIn("mock server", entry["hint"])
        self.assertNotIn("secret words", self.stream.getvalue())
        self.assertNotIn("user:pw", self.stream.getvalue())

    def test_retries_of_a_504_are_logged_with_the_run_id_from_worker_threads(self):
        class Flaky:
            calls = 0

            def execute_tool(self, call):
                Flaky.calls += 1
                if Flaky.calls == 1:
                    raise ApiError(504, "Gateway timeout")
                return {"id": 123, "name": "N", "fees": 1}

        token = run_id_var.set("run-504")
        self.addCleanup(run_id_var.reset, token)
        calls = [FunctionCall("change_case_fees", {"id": 123, "percentage": 0.8}, "call-1")]
        ToolExecutor(Flaky()).execute(calls)
        (entry,) = [e for e in lines(self.stream) if e["event"] == "tool_retry_504"]
        self.assertEqual((entry["run_id"], entry["call_id"], entry["attempt"]), ("run-504", "call-1", 1))

    def test_bedrock_failures_log_the_error_code_but_never_the_request_text(self):
        class ClientError(Exception):
            def __init__(self, code):
                super().__init__(f"Parameter validation failed: value was PRIVATE EMAIL TEXT ({code})")
                self.response = {"Error": {"Code": code}}

        class Runtime:
            def __init__(self, error):
                self.error = error

            def converse(self, **kwargs):
                raise self.error

        for error in (ClientError("ThrottlingException"), ClientError("AccessDeniedException")):
            with self.assertRaises((TransportError, ModelAccessError)):
                BedrockClient("model-x", runtime=Runtime(error)).chat(
                    [ConversationTurn("user", "PRIVATE EMAIL TEXT")], prompt="PRIVATE EMAIL TEXT"
                )
        events = {e["event"]: e for e in lines(self.stream)}
        self.assertEqual(events["bedrock_call_failed"]["error_code"], "ThrottlingException")
        self.assertEqual(events["bedrock_access_denied"]["error_code"], "AccessDeniedException")
        self.assertEqual(events["bedrock_access_denied"]["model_id"], "model-x")
        self.assertNotIn("PRIVATE EMAIL TEXT", self.stream.getvalue())

    def test_a_truncated_bedrock_answer_is_a_warning_and_tokens_are_logged(self):
        class Runtime:
            def converse(self, **kwargs):
                return {
                    "output": {"message": {"content": [{"text": "cut"}]}},
                    "stopReason": "max_tokens",
                    "usage": {"inputTokens": 40, "outputTokens": 1024},
                }

        BedrockClient("m", runtime=Runtime()).translate("Hello", "es")
        (entry,) = [e for e in lines(self.stream) if e["event"] == "bedrock_truncated"]
        self.assertEqual((entry["level"], entry["input_tokens"], entry["output_tokens"]), ("WARNING", 40, 1024))

    def test_parse_failures_are_logged_with_the_file_name_and_a_hint(self):
        from email_action_agent.infrastructure.email_parser import parse_email

        with self.assertRaises(EmailParseError):
            parse_email(Path("missing-dir") / "missing.txt")
        (entry,) = [e for e in lines(self.stream) if e["event"] == "email_unreadable"]
        self.assertEqual(entry["file"], "missing.txt")
        self.assertIn("MIME", entry["hint"])


class EndToEndLoggingTests(unittest.TestCase):
    def setUp(self):
        CASES_DB[123]["fees"] = 100000
        CASES_DB[456]["fees"] = 10000

    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        flask = lambda **kwargs: MockApiClient(transport=FlaskTestTransport(app), **kwargs)  # noqa: E731
        with patch("email_action_agent.cli.MockApiClient", flask), \
                patch("server.random.random", return_value=0.9), \
                patch("sys.stdout", stdout), patch("sys.stderr", stderr):
            code = main(list(args))
        return code, stdout.getvalue(), stderr.getvalue()

    def tearDown(self):
        configure_logging("off")

    def test_a_debug_run_logs_every_stage_without_email_text_or_business_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.log"
            emails = [str(ROOT / "emails" / name) for name in ("1.txt", "2.txt", "3.txt")]
            code, stdout, _ = self.run_cli("--log-level", "debug", "--log-file", str(path), "--email", *emails)
            configure_logging("off")
            text = path.read_text(encoding="utf-8")
            entries = [json.loads(line) for line in text.splitlines()]
        self.assertEqual(code, 0)
        events = {entry["event"] for entry in entries}
        self.assertTrue({"run_configured", "email_parsed", "run_started", "model_response", "policy_decision",
                         "gateway_decision", "tool_call", "email_outcome", "run_finished"} <= events)
        # Everything that happens during one email carries the same run id.
        by_run = {}
        for entry in entries:
            if entry.get("run_id"):
                by_run.setdefault(entry["run_id"], []).append(entry["event"])
        self.assertEqual(len(by_run), 3)
        for forbidden in ("discount case", "jon@example.com", "Project Important", "Project Boring", "wrote:"):
            self.assertNotIn(forbidden, text)
        self.assertEqual(json.loads(stdout)[0]["status"], "succeeded")

    def test_logging_is_silent_and_output_unchanged_by_default(self):
        code, stdout, stderr = self.run_cli("--email", str(ROOT / "emails" / "1.txt"))
        self.assertEqual(code, 0)
        self.assertEqual(stderr, "")
        self.assertEqual(json.loads(stdout)[0]["status"], "succeeded")

    def test_fatal_errors_print_a_hint_and_are_logged_with_it(self):
        class Boom:
            def __init__(self, *a, **k):
                pass

            def process_file(self, path):
                raise StateError("ledger pending")

        stream, cleanup = capture()
        self.addCleanup(cleanup)
        with patch("email_action_agent.cli.EmailActionAgent", Boom):
            code, _, stderr = self.run_cli("--email", str(ROOT / "emails" / "1.txt"))
        self.assertEqual(code, 1)
        self.assertIn("Hint:", stderr)
        stopped = [e for e in lines(stream) if e["event"] == "run_stopped"]
        self.assertEqual(stopped[0]["error_type"], "StateError")
        self.assertIn("state", stopped[0]["hint"].lower())

    def test_the_run_id_is_not_carried_over_to_a_failure_before_the_next_run_starts(self):
        stream, cleanup = capture()
        self.addCleanup(cleanup)
        agent = EmailActionAgent(object())  # the model is never reached
        agent.process_file(ROOT / "emails" / "2.txt")  # a recorded agent reply: no model call
        with self.assertRaises(EmailParseError):
            agent.process_file(ROOT / "emails" / "missing.txt")
        failed = [e for e in lines(stream) if e["event"] == "email_unreadable"]
        self.assertNotIn("run_id", failed[0])


if __name__ == "__main__":
    unittest.main()
