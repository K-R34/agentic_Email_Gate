"""Agent gateway: the single choke point between the agent and its tools."""

from dataclasses import dataclass
from email.utils import parseaddr
import hashlib
import json
from typing import Callable, Sequence

from ..domain.models import FunctionCall, ToolResult
from ..domain.tools import DEFAULT_REGISTRY, ToolRegistry
from ..errors import ApprovalRequired, AuthorizationError
from ..infrastructure.executor import ToolExecutor


def _never() -> bool:
    return False


def approval_key(message_id: str, call: FunctionCall) -> str:
    """Opaque key bound to one message, tool and exact parameters."""
    return _call_digest(message_id, call)[:12]


def idempotency_key(message_id: str, call: FunctionCall) -> str:
    """Stable per (message, tool, parameters), sent with a mutating request so that a retry can
    be recognised as one by a server that supports Idempotency-Key."""
    return _call_digest(message_id, call)[:32]


def _call_digest(message_id: str, call: FunctionCall) -> str:
    canonical = json.dumps(
        [message_id, call.name, dict(call.params)], sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class GatewayPolicy:
    # None means any sender may act; pass explicit addresses to enforce least privilege.
    allowed_senders: frozenset[str] | None = None
    allowed_tools: frozenset[str] | None = None
    max_calls_per_message: int = 10
    # Discounts deeper than this need an approval key; None disables approvals.
    approval_threshold_percent: float | None = 50.0
    approved_operations: frozenset[str] = frozenset()
    dry_run: bool = False
    kill_switch: Callable[[], bool] = _never

    def __post_init__(self) -> None:
        if self.max_calls_per_message < 1:
            raise ValueError("max_calls_per_message must be at least one")


class ToolGateway:
    """Checks every call against policy before the executor may run it."""

    def __init__(
        self,
        executor: ToolExecutor,
        policy: GatewayPolicy | None = None,
        registry: ToolRegistry = DEFAULT_REGISTRY,
    ) -> None:
        self.executor = executor
        self.policy = policy or GatewayPolicy()
        self.registry = registry

    @property
    def dry_run(self) -> bool:
        return self.policy.dry_run

    def authorize(
        self,
        calls: Sequence[FunctionCall],
        sender: str,
        already_executed: int = 0,
        message_id: str = "",
    ) -> None:
        if self.policy.kill_switch():
            raise AuthorizationError("Actions are disabled by the operator kill switch")
        allowed = self.policy.allowed_senders
        address = parseaddr(sender)[1].casefold()
        if allowed is not None and address not in allowed:
            raise AuthorizationError(f"Sender '{address or sender}' is not permitted to request actions")
        for call in calls:
            self.registry.get(call.name)
            if self.policy.allowed_tools is not None and call.name not in self.policy.allowed_tools:
                raise AuthorizationError(f"Tool '{call.name}' is not permitted for this deployment")
        if already_executed + len(calls) > self.policy.max_calls_per_message:
            raise AuthorizationError(
                f"More than {self.policy.max_calls_per_message} tool calls for one message"
            )
        self._require_approval(calls, message_id)

    def _require_approval(self, calls: Sequence[FunctionCall], message_id: str) -> None:
        threshold = self.policy.approval_threshold_percent
        if threshold is None:
            return
        pending: list[tuple[FunctionCall, str]] = []
        for call in calls:
            rule = self.registry.get(call.name).needs_approval
            key = approval_key(message_id, call)
            if rule and rule(call.params, threshold) and key not in self.policy.approved_operations:
                pending.append((call, key))
        if pending:
            described = "; ".join(
                f"{call.name}({', '.join(f'{name}={value:g}' for name, value in call.params.items())}) "
                f"[approval key {key}]"
                for call, key in pending
            )
            raise ApprovalRequired(
                f"Approval is required for a discount deeper than {threshold:g}%: {described}",
                tuple(key for _, key in pending),
            )

    def execute(
        self, calls: Sequence[FunctionCall], *, sequential: bool = False
    ) -> tuple[ToolResult, ...]:
        # authorize() runs immediately before every step, so a kill switch flipped
        # mid-run stops the next step.
        return self.executor.execute(calls, sequential=sequential)
