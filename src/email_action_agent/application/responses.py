from collections import Counter
import re
from typing import Sequence
import unicodedata

from ..domain.models import ToolResult
from ..domain.policy import DiscountIntent
from .ports import Translator

_LANGUAGE_TAG = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$")


def needs_translation(language: str) -> bool:
    return bool(_LANGUAGE_TAG.match(language)) and language.split("-")[0].casefold() != "en"


def _digit_groups(text: str) -> Counter[str]:
    # Locale formats differ ("80,000", "80.000", "80 000") but share the same digit groups.
    # Digits are normalised without int(), which refuses very long digit strings.
    groups: Counter[str] = Counter()
    for group in re.findall(r"\d+", text):
        normalised = "".join(str(unicodedata.decimal(char)) for char in group).lstrip("0")
        groups[normalised or "0"] += 1
    return groups


def localize_reply(translator: Translator, text: str, language: str) -> str | None:
    """Translate a reply, or return None if any figure changed, so the English text is kept."""
    translated = translator.translate(text, language).strip()
    if not translated or _digit_groups(translated) != _digit_groups(text):
        return None
    return translated


def compose_independent_replies(
    intents: Sequence[DiscountIntent], results: Sequence[ToolResult]
) -> tuple[str, str]:
    intents_by_case = {intent.case_id: intent for intent in intents}
    replies = [
        compose_action_reply(intents_by_case[result.call.params["id"]], (result,))
        for result in results
    ]
    statuses = [status for status, _ in replies]
    if "unknown" in statuses:
        status = "unknown"
    elif all(item == "succeeded" for item in statuses):
        status = "succeeded"
    elif "succeeded" in statuses:
        status = "partial_success"
    else:
        status = "failed"
    return status, " ".join(reply for _, reply in replies)


def compose_action_reply(
    intent: DiscountIntent, results: Sequence[ToolResult]
) -> tuple[str, str]:
    if not results:
        return "failed", "No tool result was produced; no case fee change is confirmed."

    if not intent.is_correction:
        result = results[0]
        if result.succeeded and result.data is not None:
            name = result.data.get("name", f"Case {intent.case_id}")
            fees = result.data.get("fees")
            return (
                "succeeded",
                f"Discounted {name} (Case ID {intent.case_id}) by "
                f"{_format_percent(intent.percent)}%; new fees: {_format_fees(fees)}.",
            )
        if result.outcome_unknown:
            return (
                "unknown",
                f"The discount for case {intent.case_id} may have been applied, "
                f"but its outcome is unknown: {result.error}. Do not retry without checking.",
            )
        return "failed", f"Could not discount case {intent.case_id}: {result.error or 'no result'}."

    reversal = results[0]
    new_discount = results[1] if len(results) > 1 else None
    if reversal.succeeded and new_discount is not None and new_discount.succeeded:
        restored_name = reversal.data.get("name", f"Case {reversal.call.params['id']}") if reversal.data else "Previous case"
        restored_fees = reversal.data.get("fees") if reversal.data else None
        discounted_name = new_discount.data.get("name", f"Case {intent.case_id}") if new_discount.data else f"Case {intent.case_id}"
        discounted_fees = new_discount.data.get("fees") if new_discount.data else None
        return (
            "succeeded",
            f"Correction completed: restored {restored_name} "
            f"(Case ID {reversal.call.params['id']}) to {_format_fees(restored_fees)}, "
            f"and discounted {discounted_name} (Case ID {intent.case_id}) by "
            f"{_format_percent(intent.percent)}%; new fees: {_format_fees(discounted_fees)}.",
        )

    if reversal.succeeded and new_discount is not None:
        restored_name = reversal.data.get("name", "the previous case") if reversal.data else "the previous case"
        restored_fees = reversal.data.get("fees") if reversal.data else None
        if new_discount.outcome_unknown:
            return (
                "partial_success",
                f"Partial success: restored {restored_name} "
                f"(Case ID {reversal.call.params['id']}) to {_format_fees(restored_fees)}, "
                f"but the discount for case {intent.case_id} has an unknown outcome: "
                f"{new_discount.error}. Do not retry without checking.",
            )
        return (
            "partial_success",
            f"Partial success: restored {restored_name} "
            f"(Case ID {reversal.call.params['id']}) to {_format_fees(restored_fees)}, "
            f"but the requested discount for case {intent.case_id} failed: "
            f"{new_discount.error or 'no result'}. The corrected requested state was not reached.",
        )

    if reversal.outcome_unknown:
        return (
            "unknown",
            f"The reversal for case {reversal.call.params['id']} has an unknown outcome: "
            f"{reversal.error}. The discount for case {intent.case_id} was not attempted. "
            "Do not retry without checking.",
        )
    reason = reversal.error or "the reversal did not complete"
    return (
        "failed",
        f"No correction was applied: the previous discount could not be reversed "
        f"({reason}), so the discount for case {intent.case_id} was not attempted.",
    )


def _format_percent(value: float) -> str:
    return str(int(value)) if value.is_integer() else f"{value:g}"


def _format_fees(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "unknown"
    return f"£{value:,.0f}"
