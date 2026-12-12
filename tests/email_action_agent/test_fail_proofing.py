"""Regression tests for the fail-proofing review: each test pins one technique from
docs/fail-proofing-audit.md so it cannot quietly disappear."""

from dataclasses import replace
import io
import json
import logging
from pathlib import Path
import signal
import tempfile
import time
import unittest
from unittest.mock import patch

from server import CASES_DB, app

from email_action_agent.application.agent import EmailActionAgent
from email_action_agent.application.gateway import idempotency_key
from email_action_agent.cli import main
from email_action_agent.domain.models import (
    ChatReply,
    FunctionCall,
    Interpretation,
    ProcessOutcome,
    RequestedDiscount,
)
from email_action_agent.domain.policy import extract_requests, numbers_in
from email_action_agent.errors import (
    ApiError,
    BudgetExceededError,
    EmailParseError,
    ProtocolError,
)
from email_action_agent.infrastructure import mock_client
from email_action_agent.infrastructure.bedrock_client import (
    PROMPT_FINGERPRINTS,
    BedrockClient,
    _fingerprint,
)
from email_action_agent.infrastructure.email_parser import (
    MAX_BODY_CHARS,
    MAX_EMAIL_BYTES,
    extract_quoted_history,
    parse_email,
    remove_quoted_text,
)
from email_action_agent.infrastructure.executor import ToolExecutor
from email_action_agent.infrastructure.mock_client import MockApiClient, _backoff, _retry_after
from email_action_agent.logging_setup import JsonFormatter, get_logger, log_event
from tests.email_action_agent.application.test_agent_loop import ROOT
from tests.email_action_agent.application.test_ports import FakeGateway
from tests.email_action_agent.test_logging import capture, lines
from tests.support import FlaskTestTransport

SPANISH = "aplica un 20% al caso 123"


def run(agent, text, path="1.txt"):
    message = replace(parse_email(ROOT / "emails" / path), body=text)
    with patch("email_action_agent.application.agent.parse_email", return_value=message):
        return agent.process_file(ROOT / "emails" / path)


class CallLlm:
    def chat(self, content, *, prompt=None, function_results=None):
        if function_results:
            return ChatReply((), "done")
        return ChatReply((FunctionCall("change_case_fees", {"id": 123, "percentage": 0.8}),), "")


class InboundLimitTests(unittest.TestCase):
    def write(self, directory, body: bytes):
        path = Path(directory) / "mail.eml"
        path.write_bytes(b"From: a@x.com\nMessage-ID: <1@x>\nContent-Type: text/plain\n\n" + body)
        return path

    def test_an_oversize_file_is_rejected_before_it_is_read(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(directory, b"x" * (MAX_EMAIL_BYTES + 1))
            with self.assertRaises(EmailParseError) as raised:
                parse_email(path)
        self.assertIn("file", str(raised.exception))

    def test_an_oversize_message_is_rejected_but_one_at_the_limit_is_read(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(len(parse_email(self.write(directory, b"a" * MAX_BODY_CHARS)).body), MAX_BODY_CHARS)
            with self.assertRaises(EmailParseError) as raised:
                parse_email(self.write(directory, b"a" * (MAX_BODY_CHARS + 1)))
        self.assertIn("message", str(raised.exception))


class HostileInputTests(unittest.TestCase):
    def test_very_long_digit_strings_do_not_crash_or_stall_the_readers(self):
        started = time.perf_counter()
        for text in ("case " + "7" * 100_000 + " by 20%", "5" * 100_000, "1." * 50_000 + "%",
                     "case" + " " * 100_000 + "5 5%", "5" + " " * 100_000 + "x"):
            extract_requests(text)
            numbers_in(text)
        self.assertLess(time.perf_counter() - started, 3.0)

    def test_long_quoted_blocks_are_read_in_linear_time(self):
        started = time.perf_counter()
        text = "\n".join(">" * 50 for _ in range(2000)) + "\n" + ">" * 100_000
        remove_quoted_text(text)
        extract_quoted_history(text)
        self.assertLess(time.perf_counter() - started, 3.0)

    def test_an_absurd_case_number_is_ignored_not_a_crash(self):
        self.assertEqual(extract_requests("case " + "9" * 5000 + " by 20%"), ())


class DeadlineTests(unittest.TestCase):
    def make_clock(self, step):
        state = {"now": -step}

        def clock():
            state["now"] += step
            return state["now"]

        return clock

    def test_an_email_that_runs_out_of_time_before_acting_takes_no_action(self):
        interpreter = type("I", (), {"interpret": lambda self, text: Interpretation("es", False, (RequestedDiscount(123, 20.0),))})()
        gateway = FakeGateway()
        agent = EmailActionAgent(
            CallLlm(), gateway=gateway, interpreter=interpreter,
            max_seconds_per_email=150, clock=self.make_clock(100),
        )
        outcome = run(agent, SPANISH)
        self.assertEqual(outcome.status, "failed")
        self.assertIn("time budget", outcome.reply)
        self.assertEqual(gateway.executed, [])

    def test_running_out_of_time_after_an_action_stops_further_steps_and_says_so(self):
        gateway = FakeGateway()
        agent = EmailActionAgent(CallLlm(), gateway=gateway, max_seconds_per_email=150, clock=self.make_clock(60))
        outcome = run(agent, "discount case 123 by 20%")
        self.assertEqual(outcome.status, "succeeded")
        self.assertEqual(len(gateway.executed), 1)
        self.assertIn("time budget", outcome.reply)

    def test_no_limit_means_no_deadline(self):
        agent = EmailActionAgent(CallLlm(), gateway=FakeGateway(), max_seconds_per_email=0, clock=self.make_clock(10**6))
        self.assertEqual(run(agent, "discount case 123 by 20%").status, "succeeded")


class TokenBudgetTests(unittest.TestCase):
    class Runtime:
        def __init__(self, tokens_per_call=60):
            self.calls = 0
            self.requests = []
            self.tokens = tokens_per_call
            self.stop = None

        def converse(self, **kwargs):
            self.calls += 1
            self.requests.append(kwargs)
            response = {
                "output": {"message": {"content": [{"text": "Hola"}]}},
                "usage": {"inputTokens": self.tokens, "outputTokens": self.tokens},
            }
            if self.stop:
                response["stopReason"] = self.stop
            return response

    def test_the_budget_stops_further_calls_and_warns_at_eighty_percent(self):
        stream, cleanup = capture()
        self.addCleanup(cleanup)
        runtime = self.Runtime()  # each call uses 120 tokens
        client = BedrockClient("m", runtime=runtime, max_total_tokens=200)
        client.translate("Hello", "es")  # 120 of 200: allowed
        client.translate("Hello", "es")  # allowed (120 < 200), and takes the total to 240, past 80%
        with self.assertRaises(BudgetExceededError):
            client.translate("Hello", "es")  # 240 >= 200: refused before any call is made
        self.assertEqual(runtime.calls, 2)
        events = [entry["event"] for entry in lines(stream)]
        self.assertIn("token_budget_warning", events)
        self.assertIn("token_budget_exceeded", events)

    def test_no_budget_means_unlimited(self):
        client = BedrockClient("m", runtime=self.Runtime(10**6), max_total_tokens=None)
        for _ in range(3):
            client.translate("Hello", "es")
        self.assertEqual(client.total_tokens, 6 * 10**6)

    def test_an_exceeded_budget_stops_the_whole_run(self):
        email = str(ROOT / "emails" / "1.txt")
        client = BedrockClient("m", runtime=self.Runtime(10**6), max_total_tokens=1000)
        stdout, stderr = io.StringIO(), io.StringIO()
        flask = lambda **kwargs: MockApiClient(transport=FlaskTestTransport(app), **kwargs)  # noqa: E731
        with patch("email_action_agent.cli.MockApiClient", flask), \
                patch("email_action_agent.cli.BedrockClient", lambda *a, **k: client), \
                patch("sys.stdout", stdout), patch("sys.stderr", stderr):
            code = main(["--llm", "bedrock", "--bedrock-model-id", "m", "--email", email, email, email])
        self.assertEqual(code, 1)
        self.assertIn("Token budget used up", stderr.getvalue())
        self.assertIn("Hint:", stderr.getvalue())


class GuardrailAndPromptTests(unittest.TestCase):
    def test_a_guardrail_is_sent_with_every_request_and_a_block_is_a_safe_failure(self):
        runtime = TokenBudgetTests.Runtime()
        client = BedrockClient("m", runtime=runtime, guardrail_id="gr-1", guardrail_version="3")
        client.translate("Hello", "es")
        self.assertEqual(runtime.requests[0]["guardrailConfig"],
                         {"guardrailIdentifier": "gr-1", "guardrailVersion": "3"})
        runtime.stop = "guardrail_intervened"
        with self.assertRaises(ProtocolError):
            client.translate("Hello", "es")

    def test_a_guardrail_needs_both_an_id_and_a_version(self):
        with self.assertRaises(ValueError):
            BedrockClient("m", runtime=TokenBudgetTests.Runtime(), guardrail_id="gr-1")
        stderr = io.StringIO()
        with patch("sys.stderr", stderr):
            code = main(["--bedrock-guardrail-id", "gr-1", "--email", "x.txt"])
        self.assertEqual(code, 1)
        self.assertIn("guardrail needs both", stderr.getvalue())

    def test_prompt_fingerprints_identify_each_prompt_and_change_with_it(self):
        self.assertEqual(set(PROMPT_FINGERPRINTS), {"interpret", "chat", "translate"})
        self.assertEqual(len(set(PROMPT_FINGERPRINTS.values())), 3)
        self.assertNotEqual(_fingerprint("prompt v1"), _fingerprint("prompt v2"))
        self.assertEqual(_fingerprint("prompt v1"), _fingerprint("prompt v1"))

    def test_every_model_call_logs_its_prompt_fingerprint(self):
        stream, cleanup = capture()
        self.addCleanup(cleanup)
        BedrockClient("m", runtime=TokenBudgetTests.Runtime()).translate("Hello", "es")
        (entry,) = [e for e in lines(stream) if e["event"] == "bedrock_call"]
        self.assertEqual(entry["prompt"], PROMPT_FINGERPRINTS["translate"])


class RetryTests(unittest.TestCase):
    def test_backoff_is_jittered_and_never_shorter_than_retry_after(self):
        delays = []
        with patch("email_action_agent.infrastructure.mock_client.time.sleep", delays.append):
            for _ in range(50):
                _backoff(3)
            _backoff(0, floor=2.0)
        self.assertTrue(all(0 <= delay <= 0.4 for delay in delays[:50]))
        self.assertGreater(len(set(delays[:50])), 1)
        self.assertEqual(delays[-1], 2.0)

    def test_retry_after_is_parsed_and_bounded(self):
        self.assertEqual(_retry_after("2"), 2.0)
        self.assertEqual(_retry_after("9999"), 5.0)
        for bad in (None, "", "abc", "-3", "nan", "Wed, 21 Oct 2026 07:28:00 GMT"):
            self.assertIsNone(_retry_after(bad))

    def test_a_429_from_the_model_is_retried_after_the_wait_the_server_asked_for(self):
        class Transport:
            calls = 0

            def post_json(self, url, payload, timeout, headers=None):
                Transport.calls += 1
                if Transport.calls == 1:
                    raise ApiError(429, "slow down", retry_after=2.0)
                return {"function_calls": [], "response": "ok"}

        Transport.calls = 0
        slept = []
        with patch("email_action_agent.infrastructure.mock_client.time.sleep", slept.append):
            reply = MockApiClient(transport=Transport()).chat([], prompt="x")
        self.assertEqual(reply.response, "ok")
        self.assertGreaterEqual(slept[0], 2.0)

    def test_a_client_error_is_not_retried(self):
        class Transport:
            calls = 0

            def post_json(self, url, payload, timeout, headers=None):
                Transport.calls += 1
                raise ApiError(400, "bad request")

        Transport.calls = 0
        with self.assertRaises(ApiError):
            MockApiClient(transport=Transport()).chat([], prompt="x")
        self.assertEqual(Transport.calls, 1)

    def test_a_429_on_a_tool_call_is_retried_because_the_server_declined_it(self):
        class Client:
            calls = 0

            def execute_tool(self, call):
                Client.calls += 1
                if Client.calls == 1:
                    raise ApiError(429, "slow down", retry_after=0.0)
                return {"id": 123, "name": "N", "fees": 1}

        Client.calls = 0
        with patch("email_action_agent.infrastructure.executor.time.sleep"):
            (result,) = ToolExecutor(Client()).execute([FunctionCall("change_case_fees", {"id": 123, "percentage": 0.8})])
        self.assertTrue(result.succeeded)
        self.assertEqual(result.attempts, 2)


class IdempotencyKeyTests(unittest.TestCase):
    def test_the_key_is_stable_and_specific_to_message_tool_and_parameters(self):
        call = FunctionCall("change_case_fees", {"id": 123, "percentage": 0.8})
        self.assertEqual(idempotency_key("<m1>", call), idempotency_key("<m1>", call))
        self.assertNotEqual(idempotency_key("<m1>", call), idempotency_key("<m2>", call))
        other = FunctionCall("change_case_fees", {"id": 456, "percentage": 0.8})
        self.assertNotEqual(idempotency_key("<m1>", call), idempotency_key("<m1>", other))
        self.assertEqual(len(idempotency_key("<m1>", call)), 32)

    def test_a_mutating_request_carries_the_key_as_a_header_end_to_end(self):
        CASES_DB[123]["fees"] = 100000
        transport = FlaskTestTransport(app)
        agent = EmailActionAgent(MockApiClient(transport=transport))
        with patch("server.random.random", return_value=0.9):
            outcome = agent.process_file(ROOT / "emails" / "1.txt")
        self.assertEqual(outcome.status, "succeeded")
        keyed = [headers for headers in transport.headers_seen if "Idempotency-Key" in headers]
        self.assertEqual(len(keyed), 1)
        self.assertEqual(len(keyed[0]["Idempotency-Key"]), 32)


class InterruptTests(unittest.TestCase):
    def test_an_interrupt_keeps_finished_outcomes_and_exits_130(self):
        class Agent:
            def __init__(self, *a, **k):
                pass

            def process_file(self, path):
                if Path(path).name == "second.txt":
                    raise KeyboardInterrupt
                return ProcessOutcome(str(path), "user", "succeeded", "done")

        stdout, stderr = io.StringIO(), io.StringIO()
        before = signal.getsignal(signal.SIGTERM)
        flask = lambda **kwargs: MockApiClient(transport=FlaskTestTransport(app), **kwargs)  # noqa: E731
        with patch("email_action_agent.cli.MockApiClient", flask), \
                patch("email_action_agent.cli.EmailActionAgent", Agent), \
                patch("sys.stdout", stdout), patch("sys.stderr", stderr):
            code = main(["--email", "first.txt", "second.txt", "third.txt"])
        self.assertEqual(code, 130)
        self.assertEqual([item["status"] for item in json.loads(stdout.getvalue())], ["succeeded"])
        self.assertIn("Interrupted", stderr.getvalue())
        self.assertEqual(signal.getsignal(signal.SIGTERM), before)  # the old handler is restored


class DifferentialCheckTests(unittest.TestCase):
    def agent_for(self, interpretation):
        interpreter = type("I", (), {"interpret": lambda self, text: interpretation})()
        return EmailActionAgent(CallLlm(), gateway=FakeGateway(), interpreter=interpreter)

    def test_disagreement_with_the_english_rules_is_counted_and_logged(self):
        stream, cleanup = capture()
        self.addCleanup(cleanup)
        # The text says 20% and 25 elsewhere; the model reads 25 as the percentage.
        agent = self.agent_for(Interpretation("en", False, (RequestedDiscount(123, 25.0),)))
        run(agent, "discount case 123 by 20% (invoice 25)")
        self.assertEqual(agent.trace.summary()["interpretation_mismatch"], 1)  # type: ignore[attr-defined]
        self.assertIn("interpretation_mismatch", [e["event"] for e in lines(stream)])

    def test_agreement_is_silent(self):
        agent = self.agent_for(Interpretation("en", False, (RequestedDiscount(123, 20.0),)))
        run(agent, "discount case 123 by 20%")
        self.assertNotIn("interpretation_mismatch", agent.trace.summary())  # type: ignore[attr-defined]


class RealTransportTests(unittest.TestCase):
    """The real HTTP transport against a small local server: headers, 429, errors, bad JSON."""

    @classmethod
    def setUpClass(cls):
        import threading

        from flask import Flask, jsonify, request
        from werkzeug.serving import make_server

        web = Flask("transport-test")
        logging.getLogger("werkzeug").setLevel(logging.ERROR)  # keep request lines out of test output
        cls.seen_headers = []

        @web.post("/ok")
        def ok():
            cls.seen_headers.append(dict(request.headers))
            return jsonify({"fine": True})

        @web.post("/limited")
        def limited():
            response = jsonify({"error": "slow down"})
            response.status_code = 429
            response.headers["Retry-After"] = "3"
            return response

        @web.post("/boom")
        def boom():
            response = jsonify({"error": "server broke"})
            response.status_code = 503
            return response

        @web.post("/garbage")
        def garbage():
            return "not json at all"

        cls.server = make_server("127.0.0.1", 0, web)
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join(timeout=5)

    def post(self, path, headers=None):
        return mock_client.UrllibJsonTransport().post_json(self.base + path, {"a": 1}, 5.0, headers)

    def test_the_idempotency_key_really_travels_as_an_http_header(self):
        self.assertEqual(self.post("/ok", {"Idempotency-Key": "abc123"}), {"fine": True})
        self.assertEqual(self.seen_headers[-1].get("Idempotency-Key"), "abc123")
        self.assertEqual(self.seen_headers[-1].get("Content-Type"), "application/json")

    def test_a_429_carries_the_bounded_retry_after_and_the_server_message(self):
        with self.assertRaises(ApiError) as raised:
            self.post("/limited")
        self.assertEqual((raised.exception.status_code, raised.exception.retry_after), (429, 3.0))
        self.assertIn("slow down", str(raised.exception))

    def test_server_errors_and_invalid_json_are_distinct_errors(self):
        with self.assertRaises(ApiError) as raised:
            self.post("/boom")
        self.assertEqual((raised.exception.status_code, raised.exception.retry_after), (503, None))
        with self.assertRaises(ProtocolError):
            self.post("/garbage")


class BedrockRuntimeConfigTests(unittest.TestCase):
    def test_the_real_client_is_built_with_connect_and_read_timeouts(self):
        try:
            import boto3  # noqa: F401
        except ImportError:
            self.skipTest("boto3 is not installed")
        client = BedrockClient("m", "us-east-1", timeout=30.0)
        config = client._runtime.meta.config  # type: ignore[attr-defined]
        self.assertEqual((config.connect_timeout, config.read_timeout), (10.0, 30.0))
        self.assertEqual(config.retries.get("total_max_attempts"), 3)  # one request plus two retries


class LogDepthTests(unittest.TestCase):
    def test_deeply_nested_log_values_are_cut_off_instead_of_recursing_without_limit(self):
        stream, cleanup = capture()
        self.addCleanup(cleanup)
        nested: dict = {}
        cursor = nested
        for _ in range(5000):
            cursor["x"] = {}
            cursor = cursor["x"]
        log_event(get_logger("test"), logging.INFO, "deep", value=nested)
        self.assertIn("[nested too deeply]", stream.getvalue())

    def test_a_list_that_contains_itself_is_safe_to_log(self):
        stream, cleanup = capture()
        self.addCleanup(cleanup)
        loop: list = []
        loop.append(loop)
        log_event(get_logger("test"), logging.INFO, "loop", value=loop)
        self.assertIn("[nested too deeply]", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
