"""Typed data shared by the agent components."""

from dataclasses import dataclass
from typing import Any, Literal, Mapping, TypedDict

# Language-neutral tag appended to translated replies so that, when quoted in a later email,
# they are still recognised as the agent's own words whatever language they are written in.
AGENT_REPLY_MARKER = "[email-action-agent reply]"



class ConfirmedAction(TypedDict):
    message_id: str
    sender: str
    text: str


@dataclass(frozen=True)
class ConversationTurn:
    role: Literal["user", "model"]
    text: str
    # Text quoted inside an email is claimed history, not an instruction.
    source: Literal["email", "quoted_email"] = "email"

    def as_payload(self) -> dict[str, str]:
        payload = {"role": self.role, "text": self.text}
        if self.source != "email":
            payload["source"] = self.source
        return payload


@dataclass(frozen=True)
class ParsedEmail:
    path: str
    sender: str
    message_id: str
    in_reply_to: str
    references: tuple[str, ...]
    body: str
    quoted_history: tuple[ConversationTurn, ...] = ()


@dataclass(frozen=True)
class RequestedDiscount:
    case_id: int
    percent: float


@dataclass(frozen=True)
class Interpretation:
    """A model's reading of an email in any language; unverified until grounded in the text."""

    language: str
    is_correction: bool
    requests: tuple[RequestedDiscount, ...]


@dataclass(frozen=True)
class FunctionCall:
    name: str
    params: Mapping[str, Any]
    call_id: str = ""
    # Same for the same message, tool and parameters, so a retried request can be recognised.
    idempotency_key: str = ""

    def as_payload(self) -> dict[str, Any]:
        return {"function": self.name, "params": dict(self.params)}


@dataclass(frozen=True)
class ToolResult:
    call: FunctionCall
    data: Mapping[str, Any] | None = None
    error: str | None = None
    skipped: bool = False
    outcome_unknown: bool = False
    attempts: int = 1
    latency_ms: float = 0.0

    @property
    def succeeded(self) -> bool:
        return self.error is None and not self.skipped and self.data is not None

    def as_function_result(self) -> dict[str, Any]:
        if self.succeeded and self.data is not None:
            result = dict(self.data)
        else:
            result = {"id": self.call.params.get("id")}
            if self.skipped:
                result["error"] = self.error or "Not executed"
            else:
                result["error"] = self.error or "No result returned"
        if self.call.call_id:
            result["call_id"] = self.call.call_id
        return result


@dataclass(frozen=True)
class ChatReply:
    function_calls: tuple[FunctionCall, ...]
    response: str
    attempts: int = 1


@dataclass(frozen=True)
class ProcessOutcome:
    email_path: str
    role: str
    status: str
    reply: str
    tool_results: tuple[ToolResult, ...] = ()
    model_response: str = ""
    approval_keys: tuple[str, ...] = ()
    run_id: str = ""
    # Set only when the reply was translated; reply_english keeps the original wording.
    language: str = ""
    reply_english: str = ""
