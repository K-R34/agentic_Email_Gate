"""Seeded fuzz tests: whatever an email or a model contains, the pure logic either returns a
grounded answer or raises PolicyError. It never raises anything else, because an unexpected
exception stops the whole run."""

import math
import random
import unittest

from email_action_agent.application.responses import _digit_groups
from email_action_agent.domain.models import Interpretation, RequestedDiscount
from email_action_agent.domain.policy import (
    extract_requests,
    ground_interpretation,
    numbers_in,
    validate_function_calls,
)
from email_action_agent.errors import PolicyError

ITERATIONS = 400
DIGIT_SETS = ("0123456789", "٠١٢٣٤٥٦٧٨٩", "０１２３４５６７８９")
WORDS = ("case", "Case", "caso", "案件", "discount", "by", "and", "actually", "%", "٪", "％", "#", ",", ".", ";", "\n", " ")


def random_number(rng: random.Random) -> str:
    digits = rng.choice(DIGIT_SETS)
    length = rng.choice((1, 2, 3, 5, 12, 25, 400, 5000))
    number = "".join(rng.choice(digits) for _ in range(length))
    if rng.random() < 0.3 and length < 400:
        number += rng.choice((".", ",")) + "".join(rng.choice(digits) for _ in range(rng.randint(1, 3)))
    return number


def random_text(rng: random.Random) -> str:
    parts = []
    for _ in range(rng.randint(1, 12)):
        parts.append(random_number(rng) if rng.random() < 0.45 else rng.choice(WORDS))
    return " ".join(parts)


def random_interpretation(rng: random.Random, text: str) -> Interpretation:
    found = sorted(numbers_in(text))
    requests = []
    for _ in range(rng.randint(0, 3)):
        pick = rng.random()
        if pick < 0.4 and found:
            value = rng.choice(found)
            case_id = int(value) if math.isfinite(value) and value < 10**15 else 10**400
        elif pick < 0.6:
            case_id = rng.choice((0, -5, 10**400, 2**63, 123))
        else:
            case_id = rng.randint(1, 999)
        percent = rng.choice((0.0, -1.0, 20.0, 99.9, 100.0, 1e308, float("inf"), float("nan"), rng.uniform(0, 100)))
        requests.append(RequestedDiscount(case_id, percent))
    return Interpretation("xx", rng.random() < 0.3, tuple(requests))


def random_call(rng: random.Random):
    shape = rng.random()
    if shape < 0.15:
        return rng.choice((None, 7, "x", [], {}, {"function": 1}))
    params = {
        "id": rng.choice((123, 456, 10**400, -1, True, 1.5, "1", None)),
        "percentage": rng.choice((0.8, 1.25, 1.0, 0, -0.5, 5, float("nan"), float("inf"), "0.8", None, True)),
    }
    if rng.random() < 0.1:
        params["extra"] = 1
    name = "change_case_fees" if rng.random() < 0.9 else rng.choice(("drop_table", "", None, 5))
    return {"function": name, "params": params}


class FuzzTests(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(20261206)

    def test_reading_any_text_never_raises_anything_but_policy_error(self):
        for _ in range(ITERATIONS):
            text = random_text(self.rng)
            numbers_in(text)
            try:
                extract_requests(text)
            except PolicyError:
                pass

    def test_grounding_never_accepts_a_number_the_email_does_not_contain(self):
        for _ in range(ITERATIONS):
            text = random_text(self.rng)
            interpretation = random_interpretation(self.rng, text)
            try:
                intents = ground_interpretation(text, interpretation)
            except PolicyError:
                continue
            found = numbers_in(text)
            for intent in intents:
                self.assertTrue(any(math.isclose(intent.case_id, value, rel_tol=0, abs_tol=1e-9) for value in found))
                self.assertTrue(any(math.isclose(intent.percent, value, rel_tol=0, abs_tol=1e-9) for value in found))
                self.assertTrue(0 < intent.percent < 100)

    def test_validating_any_model_output_never_raises_anything_but_policy_error(self):
        for _ in range(ITERATIONS):
            text = random_text(self.rng)
            calls = [random_call(self.rng) for _ in range(self.rng.randint(0, 3))]
            try:
                accepted, _ = validate_function_calls(calls, text, {123: 0.8}, frozenset())
            except PolicyError:
                continue
            requested = {intent.case_id for intent in extract_requests(text)}
            for call in accepted:
                if call.params["percentage"] < 1.0:
                    self.assertIn(call.params["id"], requested)

    def test_comparing_figures_in_a_reply_never_fails_on_odd_digits(self):
        for _ in range(ITERATIONS):
            _digit_groups(random_text(self.rng))


if __name__ == "__main__":
    unittest.main()
