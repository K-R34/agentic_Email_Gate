"""Ports: the interfaces the agent depends on, so each side can be swapped or faked."""

from typing import Any, Mapping, Protocol, Sequence

from ..domain.models import (
    ChatReply,
    ConfirmedAction,
    ConversationTurn,
    FunctionCall,
    Interpretation,
    ProcessOutcome,
    ToolResult,
)


class Interpreter(Protocol):
    """Reads an email written in any language into structured, still unverified requests."""

    def interpret(self, text: str) -> Interpretation:
        ...


class Translator(Protocol):
    """Renders the agent's own reply in the sender's language."""

    def translate(self, text: str, language: str) -> str:
        ...


class LlmClient(Protocol):
    """A function-calling model: proposes tool calls and words the outcome."""

    def chat(
        self,
        content: list[ConversationTurn],
        *,
        prompt: str | None = None,
        function_results: Sequence[Mapping[str, Any]] | None = None,
    ) -> ChatReply:
        ...


class ToolGatewayPort(Protocol):
    """The only way the agent reaches tools: authorize first, then execute."""

    @property
    def dry_run(self) -> bool:
        ...

    def authorize(
        self,
        calls: Sequence[FunctionCall],
        sender: str,
        already_executed: int = 0,
        message_id: str = "",
    ) -> None:
        ...

    def execute(
        self, calls: Sequence[FunctionCall], *, sequential: bool = False
    ) -> tuple[ToolResult, ...]:
        ...


class MemoryStore(Protocol):
    """Durable record of confirmed actions with a fail-closed pending marker."""

    @property
    def data(self) -> Any:
        ...

    def begin(self) -> None:
        ...

    def finish(
        self,
        active_discounts: dict[int, float],
        confirmed_actions: dict[int, ConfirmedAction],
        processed_ids: set[str],
        expected_fees: dict[int, int],
    ) -> None:
        ...


class TraceSink(Protocol):
    run_id: str

    def start_run(self, message_id: str, email_path: str) -> str:
        ...

    def finish_run(self, status: str, steps: int) -> None:
        ...

    def count(self, name: str, amount: int = 1) -> None:
        ...

    def emit(self, event: str, **fields: Any) -> None:
        ...


class Notifier(Protocol):
    """Delivers the final reply to the user (for example by sending an email)."""

    def send(self, outcome: ProcessOutcome) -> None:
        ...
