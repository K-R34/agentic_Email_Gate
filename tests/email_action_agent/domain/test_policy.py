import unittest

from email_action_agent.domain.policy import validate_function_calls
from email_action_agent.errors import PolicyError


def call(case_id, multiplier):
    return {
        "function": "change_case_fees",
        "params": {"id": case_id, "percentage": multiplier},
    }


class PolicyTests(unittest.TestCase):
    def test_accepts_discount_matching_current_instruction(self):
        calls, sequential = validate_function_calls(
            [call(123, 0.8)], "discount case 123 by 20%", {}
        )
        self.assertEqual(calls[0].params["id"], 123)
        self.assertEqual(calls[0].params["percentage"], 0.8)
        self.assertFalse(sequential)

    def test_accepts_only_matching_independent_calls_in_any_order(self):
        prompt = "discount case 123 by 20% and discount case 456 by 10%"
        calls, sequential = validate_function_calls(
            [call(456, 0.9), call(123, 0.8)], prompt, {}
        )
        self.assertEqual([item.params["id"] for item in calls], [456, 123])
        self.assertFalse(sequential)
        for invalid in (
            [call(123, 0.8), call(123, 0.8)],
            [call(123, 0.8), call(456, 0.8)],
            [call(123, 0.8), call(789, 0.9)],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(PolicyError):
                validate_function_calls(invalid, prompt, {})

    def test_accepts_calls_grounded_in_free_form_wording(self):
        calls, _ = validate_function_calls(
            [call(123, 0.8)], "Hi, could you please take 20% off case 123? Thanks", {}
        )
        self.assertEqual(calls[0].params["id"], 123)
        with self.assertRaises(PolicyError):
            validate_function_calls(
                [call(123, 0.5)], "Hi, could you please take 20% off case 123?", {}
            )

    def test_accepts_one_step_of_independent_instructions_but_never_repeats_a_case(self):
        prompt = "discount case 123 by 20% and discount case 456 by 10%"
        first, _ = validate_function_calls([call(123, 0.8)], prompt, {})
        self.assertEqual(first[0].params["id"], 123)
        second, _ = validate_function_calls([call(456, 0.9)], prompt, {}, {123})
        self.assertEqual(second[0].params["id"], 456)
        with self.assertRaises(PolicyError):
            validate_function_calls([call(123, 0.8)], prompt, {}, {123})

    def test_rejects_reversal_without_correction_and_noop_multiplier(self):
        with self.assertRaises(PolicyError):
            validate_function_calls(
                [call(123, 1.25), call(456, 0.8)], "discount case 456 by 20%", {123: 0.8}
            )
        with self.assertRaises(PolicyError):
            validate_function_calls([call(123, 1.0)], "discount case 123 by 20%", {})

    def test_rejects_email_without_a_stated_instruction(self):
        with self.assertRaises(PolicyError):
            validate_function_calls([call(123, 0.8)], "please help with my case", {})

    def test_rejects_non_independent_instructions_and_ambiguous_correction(self):
        for prompt in (
            "discount case 123 by 20% and discount case 123 by 10%",
            "discount case 123 by 20% and actually I meant discount case 456 by 20%",
        ):
            with self.subTest(prompt=prompt), self.assertRaises(PolicyError):
                validate_function_calls([call(123, 0.8)], prompt, {})
        with self.assertRaises(PolicyError):
            validate_function_calls(
                [call(123, 1.25), call(456, 0.8)],
                "actually I meant discount case 456 by 20%",
                {123: 0.8, 789: 0.9},
            )

    def test_rejects_mismatched_target_and_percentage(self):
        with self.assertRaises(PolicyError):
            validate_function_calls(
                [call(456, 0.8)], "discount case 123 by 20%", {}
            )
        with self.assertRaises(PolicyError):
            validate_function_calls(
                [call(123, 0.7)], "discount case 123 by 20%", {}
            )

    def test_rejects_unknown_tool_and_extra_parameters(self):
        unknown_tool = {
            "function": "delete_case",
            "params": {"id": 123, "percentage": 0.8},
        }
        extra_parameter = {
            "function": "change_case_fees",
            "params": {"id": 123, "percentage": 0.8, "approved": True},
        }
        with self.assertRaises(PolicyError):
            validate_function_calls(
                [unknown_tool], "discount case 123 by 20%", {}
            )
        with self.assertRaises(PolicyError):
            validate_function_calls(
                [extra_parameter], "discount case 123 by 20%", {}
            )

    def test_rejects_hallucinated_reversal_as_whole_batch(self):
        with self.assertRaises(PolicyError):
            validate_function_calls(
                [call(123, 1.5), call(456, 0.8)],
                "actually I meant discount case 456 by 20%",
                {123: 0.8},
            )

    def test_accepts_derived_reversal_and_new_discount(self):
        calls, sequential = validate_function_calls(
            [call(123, 1.25), call(456, 0.8)],
            "actually I meant discount case 456 by 20%",
            {123: 0.8},
        )
        self.assertEqual([item.params["id"] for item in calls], [123, 456])
        self.assertTrue(sequential)

    def test_correction_without_confirmed_prior_action_is_rejected(self):
        with self.assertRaises(PolicyError):
            validate_function_calls(
                [call(456, 0.8)],
                "actually I meant discount case 456 by 20%",
                {},
            )


if __name__ == "__main__":
    unittest.main()
