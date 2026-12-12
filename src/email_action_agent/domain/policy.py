from dataclasses import dataclass
import math
import re
from typing import AbstractSet, Any, Mapping, Sequence

from ..errors import AmbiguousRequestError, PolicyError
from .models import FunctionCall, Interpretation
from .tools import CHANGE_CASE_FEES, DEFAULT_REGISTRY


_TOOL_NAME = CHANGE_CASE_FEES.name
# Patterns run on text from outside, so every quantifier is bounded and a number can only start
# at the beginning of a run of digits. Otherwise one very long digit string costs quadratic time
# or an integer too large to convert.
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_CLAUSE_SEPARATORS = re.compile(r"\band\b|[,;\n]|\.(?!\d)", re.IGNORECASE)
_CASE_REFERENCE = re.compile(r"\bcase\s{0,10}#?\s{0,10}(\d{1,12})\b", re.IGNORECASE)
_PERCENT = re.compile(r"(?<!\d)(\d{1,12}(?:\.\d{1,12})?)\s{0,10}%")
_CORRECTION_MARKER = re.compile(r"\b(?:actually|i meant|correction|instead)\b", re.IGNORECASE)
_TOLERANCE = 1e-9
MAX_CASE_ID = 10**12
_MAX_NUMBER_CHARS = 30


@dataclass(frozen=True)
class DiscountIntent:
    case_id: int
    percent: float
    multiplier: float
    is_correction: bool


def intent_for(case_id: int, percent: float, is_correction: bool = False) -> DiscountIntent:
    return DiscountIntent(
        case_id=case_id,
        percent=percent,
        multiplier=1.0 - percent / 100.0,
        is_correction=is_correction,
    )


def is_correction_text(text: str) -> bool:
    return _CORRECTION_MARKER.search(text) is not None


def extract_requests(text: str) -> tuple[DiscountIntent, ...]:
    """Find the (case, percentage) pairs the email itself states, one per clause.

    This is a grounding aid, not the interpreter: the model decides what to call and
    the policy only accepts calls that these stated facts can explain.
    """
    correction = is_correction_text(text)
    requests: list[DiscountIntent] = []
    for clause in _CLAUSE_SEPARATORS.split(text):
        cases = _CASE_REFERENCE.findall(clause)
        percents = _PERCENT.findall(clause)
        if len(cases) != 1 or len(percents) != 1:
            continue
        percent = float(percents[0])
        requests.append(intent_for(int(cases[0]), percent, correction))
    return _check_requests(requests, correction)


def _check_requests(
    requests: list[DiscountIntent], correction: bool
) -> tuple[DiscountIntent, ...]:
    for request in requests:
        if not 0 < request.percent < 100:
            raise PolicyError("Discount percentage must be greater than 0 and less than 100")
    if len({request.case_id for request in requests}) != len(requests):
        raise PolicyError("Independent instructions must refer to different cases")
    if correction and len(requests) > 1:
        raise PolicyError("Corrections cannot be combined with other instructions")
    return tuple(requests)


def numbers_in(text: str) -> set[float]:
    """Every number written with digits in any script (Latin, Arabic-Indic, fullwidth, ...)."""
    values: set[float] = set()
    for token in _NUMBER.findall(text):
        if len(token) > _MAX_NUMBER_CHARS:
            continue  # no real case number or percentage is this long
        values.add(float(token.replace(",", ".")))
        if "," in token or "." in token:
            values.add(float(re.sub(r"[.,]", "", token)))
    return values


def ground_interpretation(text: str, interpretation: Interpretation) -> tuple[DiscountIntent, ...]:
    """Accept a model's reading of an email in any language only where the email backs it.

    The language is not checked: each case number and percentage the model reports must
    appear as digits in the email itself, so the model cannot invent them. Numbers written
    as words are never trusted.
    """
    found = numbers_in(text)
    requests: list[DiscountIntent] = []
    for item in interpretation.requests:
        # Range checks come first: they keep absurd model output away from float arithmetic.
        if not 0 < item.case_id <= MAX_CASE_ID:
            raise PolicyError("The case number is outside the supported range")
        if not math.isfinite(item.percent):
            raise PolicyError("The percentage is not a finite number")
        if not any(math.isclose(item.case_id, value, rel_tol=0, abs_tol=_TOLERANCE) for value in found):
            raise PolicyError(f"Case number {item.case_id} does not appear as digits in the email")
        if not any(math.isclose(item.percent, value, rel_tol=0, abs_tol=_TOLERANCE) for value in found):
            raise PolicyError(f"Percentage {item.percent:g} does not appear as digits in the email")
        requests.append(intent_for(item.case_id, item.percent, interpretation.is_correction))
    return _check_requests(requests, interpretation.is_correction)


def _parse_call(raw_call: Any) -> FunctionCall:
    return DEFAULT_REGISTRY.parse_call(raw_call)


def validate_function_calls(
    raw_calls: Sequence[Any],
    prompt: str,
    active_discounts: Mapping[int, float],
    attempted_cases: AbstractSet[int] = frozenset(),
    requests: Sequence[DiscountIntent] | None = None,
) -> tuple[tuple[FunctionCall, ...], bool]:
    """Accept a model-proposed batch only if the email and thread state explain every call.

    The batch is all-or-nothing: one invalid call rejects every call. Cases listed in
    ``attempted_cases`` were already tried (with any outcome) and are never repeated.
    ``requests`` are the instructions already read from the email (for example by a
    multilingual interpreter); without them they are extracted from ``prompt``.
    """
    if not raw_calls:
        raise PolicyError("The model returned no function calls")
    calls = tuple(_parse_call(raw_call) for raw_call in raw_calls)
    if requests is None:
        requests = extract_requests(prompt)
    if not requests:
        raise PolicyError("The email does not state a supported discount instruction")

    reversals = [call for call in calls if call.params["percentage"] > 1.0 + _TOLERANCE]
    discounts = [call for call in calls if call.params["percentage"] < 1.0 - _TOLERANCE]
    if len(reversals) + len(discounts) != len(calls):
        raise PolicyError("Every call must change the fees (multiplier must not be 1)")
    if list(calls) != reversals + discounts:
        raise PolicyError("Reversals must come before new discounts")
    case_ids = [call.params["id"] for call in calls]
    if len(set(case_ids)) != len(case_ids):
        raise PolicyError("A case may appear only once in a batch")
    if not attempted_cases.isdisjoint(case_ids):
        raise PolicyError("A case already attempted for this email cannot be changed again")

    intent = requests[0]
    if not intent.is_correction:
        if reversals:
            raise PolicyError("A reversal is only allowed when correcting an earlier discount")
        wanted = {request.case_id: request for request in requests}
        for call in discounts:
            request = wanted.get(call.params["id"])
            if request is None or not math.isclose(
                call.params["percentage"], request.multiplier, rel_tol=0, abs_tol=_TOLERANCE
            ):
                raise PolicyError("Function calls do not match the requested cases and discounts")
        return calls, False

    if attempted_cases:
        raise PolicyError("A correction must be proposed as one batch")
    requested_call = FunctionCall(
        name=_TOOL_NAME,
        params={"id": intent.case_id, "percentage": intent.multiplier},
    )
    if len(active_discounts) > 1:
        raise AmbiguousRequestError(
            "Correction has multiple confirmed prior discounts and is ambiguous",
            tuple(sorted(active_discounts)),
        )
    prior_discount = next(
        (
            (case_id, multiplier)
            for case_id, multiplier in reversed(tuple(active_discounts.items()))
            if case_id != intent.case_id and 0 < multiplier < 1
        ),
        None,
    )
    if prior_discount is None:
        raise PolicyError("Correction has no confirmed prior discount to reverse")

    prior_case_id, prior_multiplier = prior_discount
    reversal = FunctionCall(
        name=_TOOL_NAME,
        params={"id": prior_case_id, "percentage": 1.0 / prior_multiplier},
    )
    expected = (reversal, requested_call)
    if len(calls) != len(expected) or any(
        not _matches(actual, wanted) for actual, wanted in zip(calls, expected)
    ):
        raise PolicyError("Correction calls do not match the confirmed reversal and new discount")
    return calls, True


def _matches(actual: FunctionCall, expected: FunctionCall) -> bool:
    return (
        actual.name == expected.name
        and actual.params.get("id") == expected.params.get("id")
        and math.isclose(
            float(actual.params.get("percentage", 0)),
            float(expected.params.get("percentage", 0)),
            rel_tol=0,
            abs_tol=1e-9,
        )
    )
