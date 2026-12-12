class AgentError(Exception):
    """Base class for expected input and service errors."""


class EmailParseError(AgentError):
    """An email file could not be parsed into a usable message."""


class PolicyError(AgentError):
    """A proposed tool call does not comply with execution policy."""


class AuthorizationError(PolicyError):
    """The gateway refused the request: sender, tool or runtime state is not permitted."""


class AmbiguousRequestError(PolicyError):
    """The request can be read more than one way; a human must say which is meant."""

    def __init__(self, message: str, candidates: tuple[int, ...] = ()) -> None:
        super().__init__(message)
        self.candidates = candidates


class ApprovalRequired(PolicyError):
    """A consequential operation needs explicit approval bound to its exact parameters."""

    def __init__(self, message: str, keys: tuple[str, ...]) -> None:
        super().__init__(message)
        self.keys = keys


class ApiError(AgentError):
    def __init__(self, status_code: int, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        # Seconds the server asked us to wait (Retry-After), if it said.
        self.retry_after = retry_after


class TransportError(AgentError):
    """A request failed without a reliable HTTP response."""


class ProtocolError(AgentError):
    """A mock endpoint returned an invalid response shape."""


class ModelAccessError(AgentError):
    """The language model rejected our credentials or access. Retrying cannot help, so the
    run stops instead of repeating the same failing call for every email."""


class BudgetExceededError(ModelAccessError):
    """The run used its token budget. It stops, like any other error that no retry can fix."""


class StateError(AgentError):
    """Local execution state is unavailable or cannot be trusted."""
