import unittest

from email_action_agent.application.responses import (
    compose_action_reply,
    compose_independent_replies,
)
from email_action_agent.domain.models import FunctionCall, ToolResult
from email_action_agent.domain.policy import DiscountIntent


def call(case_id, multiplier=0.8):
    return FunctionCall("change_case_fees", {"id": case_id, "multiplier": multiplier})


def ok(case_id, name, fees):
    return ToolResult(call(case_id), data={"id": case_id, "name": name, "fees": fees})


def failed(case_id, error="boom", outcome_unknown=False):
    return ToolResult(call(case_id), error=error, outcome_unknown=outcome_unknown)


def discount(case_id, percent=20, is_correction=False):
    return DiscountIntent(case_id, percent, 1 - percent / 100, is_correction)


class InitialRequestReplyTests(unittest.TestCase):
    def test_success_reports_name_percent_and_new_fees(self):
        status, reply = compose_action_reply(discount(456), (ok(456, "Project Boring", 8000),))

        self.assertEqual(status, "succeeded")
        self.assertEqual(
            reply,
            "Discounted Project Boring (Case ID 456) by 20%; new fees: £8,000.",
        )

    def test_fractional_percent_is_not_rounded(self):
        _, reply = compose_action_reply(discount(456, 12.5), (ok(456, "Project Boring", 8750),))

        self.assertIn("by 12.5%", reply)

    def test_missing_fees_are_reported_as_unknown(self):
        _, reply = compose_action_reply(discount(456), (ok(456, "Project Boring", True),))

        self.assertIn("new fees: unknown", reply)

    def test_failure_and_unknown_outcome_are_distinguished(self):
        failure = compose_action_reply(discount(456), (failed(456, "not found"),))
        unknown = compose_action_reply(
            discount(456), (failed(456, "timed out", outcome_unknown=True),)
        )

        self.assertEqual(failure[0], "failed")
        self.assertIn("not found", failure[1])
        self.assertEqual(unknown[0], "unknown")
        self.assertIn("Do not retry without checking", unknown[1])

    def test_no_results_is_a_failure(self):
        status, reply = compose_action_reply(discount(456), ())

        self.assertEqual(status, "failed")
        self.assertIn("no case fee change is confirmed", reply)


class CorrectionReplyTests(unittest.TestCase):
    intent = discount(456, is_correction=True)

    def test_full_correction_reports_both_steps(self):
        status, reply = compose_action_reply(
            self.intent,
            (ok(123, "Project Hard", 100000), ok(456, "Project Boring", 8000)),
        )

        self.assertEqual(status, "succeeded")
        self.assertIn("restored Project Hard (Case ID 123) to £100,000", reply)
        self.assertIn("discounted Project Boring (Case ID 456) by 20%", reply)

    def test_failed_new_discount_is_partial_success(self):
        status, reply = compose_action_reply(
            self.intent, (ok(123, "Project Hard", 100000), failed(456, "rejected"))
        )

        self.assertEqual(status, "partial_success")
        self.assertIn("requested discount for case 456 failed: rejected", reply)

    def test_unknown_new_discount_is_partial_success_with_warning(self):
        status, reply = compose_action_reply(
            self.intent,
            (ok(123, "Project Hard", 100000), failed(456, "timed out", outcome_unknown=True)),
        )

        self.assertEqual(status, "partial_success")
        self.assertIn("unknown outcome", reply)

    def test_failed_reversal_means_nothing_was_applied(self):
        status, reply = compose_action_reply(self.intent, (failed(123, "locked"),))

        self.assertEqual(status, "failed")
        self.assertIn("No correction was applied", reply)
        self.assertIn("locked", reply)

    def test_unknown_reversal_outcome_is_reported_as_unknown(self):
        status, reply = compose_action_reply(
            self.intent, (failed(123, "timed out", outcome_unknown=True),)
        )

        self.assertEqual(status, "unknown")
        self.assertIn("was not attempted", reply)


class IndependentRepliesTests(unittest.TestCase):
    intents = (discount(123), discount(456))

    def test_all_successful(self):
        status, reply = compose_independent_replies(
            self.intents, (ok(123, "Project Hard", 80000), ok(456, "Project Boring", 8000))
        )

        self.assertEqual(status, "succeeded")
        self.assertIn("Case ID 123", reply)
        self.assertIn("Case ID 456", reply)

    def test_mixed_results_are_partial_success(self):
        status, _ = compose_independent_replies(
            self.intents, (ok(123, "Project Hard", 80000), failed(456))
        )

        self.assertEqual(status, "partial_success")

    def test_unknown_outcome_takes_priority(self):
        status, _ = compose_independent_replies(
            self.intents,
            (ok(123, "Project Hard", 80000), failed(456, "timed out", outcome_unknown=True)),
        )

        self.assertEqual(status, "unknown")

    def test_all_failed(self):
        status, _ = compose_independent_replies(self.intents, (failed(123), failed(456)))

        self.assertEqual(status, "failed")


if __name__ == "__main__":
    unittest.main()
