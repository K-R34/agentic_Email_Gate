from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from email_action_agent.application.agent import EmailActionAgent
from email_action_agent.errors import ApiError
from email_action_agent.infrastructure.email_parser import parse_email
from email_action_agent.infrastructure.mock_client import MockApiClient
from email_action_agent.infrastructure.trace import TraceRecorder
from tests.email_action_agent.application.test_agent_loop import ROOT, run_email
from tests.support import ScriptedTransport, model_calls


DONE = {"function_calls": [], "response": "Done"}


def events(trace, name):
    return [event for event in trace.events if event["event"] == name]


class TraceTests(unittest.TestCase):
    def test_records_the_full_trajectory_of_a_run(self):
        trace = TraceRecorder()
        transport = ScriptedTransport([model_calls((123, 0.8)), DONE])
        outcome = run_email(transport, "discount case 123 by 20%", trace=trace)

        self.assertEqual(
            [event["event"] for event in trace.events],
            [
                "run_started",
                "model_response",
                "policy_decision",
                "gateway_decision",
                "tool_call",
                "model_response",
                "run_finished",
            ],
        )
        self.assertEqual(len({event["run_id"] for event in trace.events}), 1)
        self.assertEqual(trace.events[0]["run_id"], outcome.run_id)
        tool_event = events(trace, "tool_call")[0]
        self.assertEqual(tool_event["call_id"], "call-0001")
        self.assertEqual(tool_event["outcome"], "succeeded")
        self.assertEqual(tool_event["params"], {"id": 123, "percentage": 0.8})
        self.assertEqual(events(trace, "run_finished")[0]["status"], "succeeded")

    def test_never_records_email_text_or_sender(self):
        trace = TraceRecorder()
        run_email(ScriptedTransport([model_calls((123, 0.8)), DONE]), "discount case 123 by 20%", trace=trace)
        serialized = json.dumps(trace.events)
        self.assertNotIn("discount case 123", serialized)
        self.assertNotIn("jon@example.com", serialized)

    def test_counts_rejections_and_tool_failures(self):
        trace = TraceRecorder()
        run_email(
            ScriptedTransport([model_calls((123, 0.5)), DONE]), "discount case 123 by 20%", trace=trace
        )
        run_email(
            ScriptedTransport(
                [model_calls((123, 0.8)), DONE], tool_errors={123: ApiError(404, "not found")}
            ),
            "discount case 123 by 20%",
            trace=trace,
        )
        summary = trace.summary()
        self.assertEqual(summary["policy_rejected"], 1)
        self.assertEqual(summary["policy_accepted"], 1)
        self.assertEqual(summary["policy_rejection_rate"], 0.5)
        self.assertEqual(summary["tool_failed"], 1)
        self.assertEqual(summary["tool_call_success_rate"], 0.0)
        self.assertEqual(summary["outcome_rejected"], 1)

    def test_counts_empty_model_responses_and_retries(self):
        trace = TraceRecorder()
        client = MockApiClient(
            transport=ScriptedTransport(
                [
                    {"function_calls": [], "response": ""},
                    model_calls((123, 0.8)),
                    DONE,
                ]
            )
        )
        agent = EmailActionAgent(client, trace=trace)
        message = replace(parse_email(ROOT / "emails" / "1.txt"), body="discount case 123 by 20%")
        with patch("email_action_agent.application.agent.parse_email", return_value=message):
            agent.process_file(ROOT / "emails" / "1.txt")
        self.assertEqual(trace.summary()["model_retries"], 1)
        self.assertEqual(events(trace, "model_response")[0]["attempts"], 2)

    def test_writes_json_lines_when_a_path_is_given(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            trace = TraceRecorder(path)
            run_email(
                ScriptedTransport([model_calls((123, 0.8)), DONE]),
                "discount case 123 by 20%",
                trace=trace,
            )
            trace.emit_summary()
            lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(lines[0]["event"], "run_started")
        self.assertEqual(lines[-1]["event"], "metrics_summary")
        self.assertEqual(lines[-1]["tool_succeeded"], 1)

    def test_tool_retries_and_latency_are_recorded(self):
        trace = TraceRecorder()
        transport = ScriptedTransport([model_calls((123, 0.8)), DONE])
        original = transport.post_json
        attempts = []

        def flaky(url, payload, timeout, headers=None):
            if not url.endswith("/chat") and not attempts:
                attempts.append(1)
                raise ApiError(504, "Gateway timeout")
            return original(url, payload, timeout)

        transport.post_json = flaky
        run_email(transport, "discount case 123 by 20%", trace=trace)
        tool_event = events(trace, "tool_call")[0]
        self.assertEqual(tool_event["attempts"], 2)
        self.assertGreaterEqual(tool_event["latency_ms"], 0)
        self.assertEqual(trace.summary()["tool_retries"], 1)


if __name__ == "__main__":
    unittest.main()
