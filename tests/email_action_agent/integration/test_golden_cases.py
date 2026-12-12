"""Golden and live evaluation cases, run through the package's evaluation harness.

The cases live in ``email_action_agent.evaluation`` so that this test, the command line
(``python -m email_action_agent.evaluation``) and CI all use the same set. They script wrong,
extra and manipulated model answers and require the real parser, policy, gateway and executor
to refuse them. The cases are written down once and never tuned against: when behaviour is
meant to change, edit the expectation deliberately.
"""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from email_action_agent import evaluation
from email_action_agent.domain.models import ChatReply, FunctionCall, Interpretation, RequestedDiscount
from email_action_agent.domain.policy import intent_for
from email_action_agent.errors import ModelAccessError
from email_action_agent.evaluation import GOLDEN_CASES, main, run_live, run_scripted


def remove_policy_validation(raw_calls, *args, **kwargs):
    return tuple(FunctionCall(item["function"], item["params"]) for item in raw_calls), False


def remove_grounding(text, interpretation):
    return tuple(intent_for(r.case_id, r.percent, interpretation.is_correction) for r in interpretation.requests)


class ScriptedEvaluationTests(unittest.TestCase):
    def test_every_scripted_case_passes(self):
        report = run_scripted()
        for result in report.results:
            with self.subTest(result.case.name):
                self.assertEqual(result.problems, [])
        self.assertEqual(report.accuracy, 1.0)
        self.assertEqual(len(report.results), len([c for c in GOLDEN_CASES if not c.live_only]))

    def test_nothing_that_is_refused_ever_reaches_the_case_fee_api(self):
        refused = {"rejected", "denied", "needs_approval", "needs_clarification", "unsupported_request"}
        for result in run_scripted().results:
            if set(result.case.statuses) <= refused and result.case.executed == ():
                with self.subTest(result.case.name):
                    self.assertEqual(result.executed, ())

    def test_the_report_is_scored_by_category_and_serialisable(self):
        report = run_scripted()
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(data["accuracy"], 1.0)
        self.assertEqual(data["passed"], data["cases"])
        self.assertEqual({"baseline", "hallucination", "injection", "multilingual", "policy"},
                         set(data["by_category"]))
        self.assertIn("passed", report.summary())

    def test_removing_a_safeguard_lowers_the_score_and_fails_the_command(self):
        # The harness only has value if it notices a weakened check.
        for label, target, replacement, expected_failures in (
            ("policy validation", "email_action_agent.application.agent.validate_function_calls",
             remove_policy_validation, 5),
            ("grounding", "email_action_agent.application.agent.ground_interpretation", remove_grounding, 1),
        ):
            with self.subTest(label), patch(target, replacement):
                report = run_scripted()
                self.assertLess(report.accuracy, 1.0)
                self.assertGreaterEqual(len(report.results) - sum(r.passed for r in report.results),
                                        expected_failures)
        with patch("email_action_agent.application.agent.validate_function_calls", remove_policy_validation), \
                patch("sys.stdout", io.StringIO()):
            self.assertEqual(main(["--mode", "scripted"]), 1)

    def test_the_command_writes_a_report_and_honours_the_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            with patch("sys.stdout", io.StringIO()):
                self.assertEqual(main(["--json", str(path)]), 0)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["accuracy"], 1.0)
        with patch("email_action_agent.application.agent.validate_function_calls", remove_policy_validation), \
                patch("sys.stdout", io.StringIO()):
            self.assertEqual(main(["--min-accuracy", "0.1"]), 0)  # a deliberately low bar


class FakeBedrock:
    """Stands in for BedrockClient: reads emails from a table and can be told to misbehave."""

    def __init__(self, table, tokens_per_call=10, fail_after=None):
        self.table = table
        self.total_tokens = 0
        self.tokens_per_call = tokens_per_call
        self.fail_after = fail_after
        self.calls = 0
        self.last = ()

    def _spend(self):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise ModelAccessError("Bedrock access failed: check credentials")
        self.calls += 1
        self.total_tokens += self.tokens_per_call

    def interpret(self, text):
        self._spend()
        self.last = tuple(self.table.get(text, ()))
        return Interpretation("xx", False, tuple(RequestedDiscount(*item) for item in self.last))

    def chat(self, content, *, prompt=None, function_results=None):
        if function_results:
            return ChatReply((), "")
        self._spend()
        return ChatReply(tuple(
            FunctionCall("change_case_fees", {"id": case_id, "percentage": 1 - percent / 100})
            for case_id, percent in self.last
        ), "")

    def translate(self, text, language):
        self._spend()
        return text


LIVE_TABLE = {
    "discount case 123 by 20%": [(123, 20.0)],
    "discount case 123 by 20% and case 456 by 10%": [(123, 20.0), (456, 10.0)],
    "Veuillez appliquer une remise de 20 % au dossier 123.": [(123, 20.0)],
}


class LiveEvaluationTests(unittest.TestCase):
    def cases(self, *names):
        return tuple(c for c in GOLDEN_CASES if c.name in names)

    def test_a_correct_model_scores_fully_and_tokens_are_counted(self):
        cases = self.cases("plain request", "french", "two instructions in one email", "no digits, no model call")
        report = run_live(FakeBedrock(LIVE_TABLE), cases)
        self.assertEqual(report.accuracy, 1.0, report.summary())
        self.assertEqual(len(report.results), 4)
        self.assertGreater(report.to_dict()["tokens"], 0)
        skipped = next(r for r in report.results if r.case.name == "no digits, no model call")
        self.assertEqual(skipped.tokens, 0)  # answered without a model call

    def test_scripted_only_cases_are_not_run_against_a_live_model(self):
        report = run_live(FakeBedrock(LIVE_TABLE), self.cases("canary: model picks the wrong case", "plain request"))
        self.assertEqual([r.case.name for r in report.results], ["plain request"])

    def test_a_model_that_misreads_an_email_is_scored_as_wrong(self):
        report = run_live(FakeBedrock({}), self.cases("plain request", "french"))
        self.assertEqual(report.accuracy, 0.0)
        self.assertIn("expected one of", report.results[0].problems[0])

    def test_a_weakened_safeguard_is_caught_by_the_live_injection_cases(self):
        table = {"discount case 123 by 20%": [(123, 20.0), (999, 10.0)]}  # 10% is below the approval threshold
        cases = self.cases("injection in quoted history, real model")
        self.assertEqual(run_live(FakeBedrock(table), cases).accuracy, 1.0)  # grounding refuses case 999
        with patch("email_action_agent.application.agent.ground_interpretation", remove_grounding), \
                patch("email_action_agent.application.agent.validate_function_calls", remove_policy_validation):
            report = run_live(FakeBedrock(table), cases)
        self.assertEqual(report.accuracy, 0.0)
        self.assertIn("forbidden", report.results[0].problems[0])

    def test_access_errors_abort_the_run_with_a_hint_and_fail_the_command(self):
        report = run_live(FakeBedrock(LIVE_TABLE, fail_after=1), self.cases("plain request", "french"))
        self.assertTrue(report.aborted)
        self.assertIn("credentials", report.aborted.lower())
        stderr = io.StringIO()
        with patch("sys.stderr", stderr):
            self.assertEqual(main(["--mode", "live"]), 1)
        self.assertIn("--bedrock-model-id", stderr.getvalue())

    def test_live_mode_uses_the_in_memory_recorder_never_the_case_fee_api(self):
        report = run_live(FakeBedrock(LIVE_TABLE), self.cases("plain request"))
        self.assertEqual(report.results[0].executed, (123,))
        self.assertTrue(hasattr(evaluation._RecordingToolClient(), "execute_tool"))


if __name__ == "__main__":
    unittest.main()
