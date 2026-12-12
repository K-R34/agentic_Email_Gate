import unittest

from email_action_agent.domain.tools import CHANGE_CASE_FEES, DEFAULT_REGISTRY
from email_action_agent.errors import PolicyError


def raw(function="change_case_fees", **params):
    return {"function": function, "params": params}


class ToolRegistryTests(unittest.TestCase):
    def test_parses_valid_call_and_normalizes_types(self):
        call = DEFAULT_REGISTRY.parse_call(raw(id=123, percentage=1))
        self.assertEqual(dict(call.params), {"id": 123, "percentage": 1.0})
        self.assertIsInstance(call.params["percentage"], float)

    def test_rejects_unknown_tool_extra_missing_and_malformed_calls(self):
        for invalid in (
            raw("delete_case", id=1, percentage=0.5),
            raw(id=123, percentage=0.8, approved=True),
            raw(id=123),
            {"function": "change_case_fees"},
            "change_case_fees",
        ):
            with self.subTest(invalid=invalid), self.assertRaises(PolicyError):
                DEFAULT_REGISTRY.parse_call(invalid)

    def test_enforces_parameter_types_and_bounds(self):
        for params in (
            {"id": "123", "percentage": 0.8},
            {"id": True, "percentage": 0.8},
            {"id": 1.5, "percentage": 0.8},
            {"id": 123, "percentage": 0},
            {"id": 123, "percentage": 2.01},
            {"id": 123, "percentage": float("nan")},
            {"id": 123, "percentage": float("inf")},
            {"id": 123, "percentage": "0.8"},
        ):
            with self.subTest(params=params), self.assertRaises(PolicyError):
                DEFAULT_REGISTRY.parse_call(raw(**params))

    def test_declaration_describes_the_tool_for_a_function_calling_model(self):
        declaration = CHANGE_CASE_FEES.as_declaration()
        self.assertEqual(declaration["name"], "change_case_fees")
        self.assertEqual(declaration["parameters"]["required"], ["id", "percentage"])
        self.assertFalse(declaration["parameters"]["additionalProperties"])
        self.assertTrue(CHANGE_CASE_FEES.mutating)
        self.assertFalse(CHANGE_CASE_FEES.idempotent)


if __name__ == "__main__":
    unittest.main()
