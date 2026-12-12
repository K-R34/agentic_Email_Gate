"""Structured logging: JSON lines with a run id, no email text, secrets redacted.

Logging is off unless asked for (``--log-level`` / ``$EMAIL_AGENT_LOG_LEVEL``), so the CLI's
output is unchanged by default. A logging problem never stops processing.
"""

import contextvars
from datetime import datetime, timezone
import json
import logging
import logging.handlers
import os
from pathlib import Path
import sys
from typing import Any, Mapping

from .errors import (
    ApiError,
    BudgetExceededError,
    EmailParseError,
    ModelAccessError,
    PolicyError,
    ProtocolError,
    StateError,
    TransportError,
)

ROOT_LOGGER = "email_action_agent"
LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}
MAX_VALUE_CHARS = 500
_SENSITIVE_KEY_PARTS = (
    "secret",
    "password",
    "authorization",
    "api_key",
    "access_key",
    "session_token",
    "credential",
)
_HANDLER_MARK = "_email_action_agent_handler"

# Correlates every log line of one email. Thread pools must copy the context to keep it.
run_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("run_id", default="")

# Without a handler Python prints warnings to stderr; library code stays silent until configured.
logging.getLogger(ROOT_LOGGER).addHandler(logging.NullHandler())


def get_logger(component: str) -> logging.Logger:
    return logging.getLogger(f"{ROOT_LOGGER}.{component}")


def log_event(
    logger: logging.Logger,
    level: int,
    event: str,
    /,
    *,
    exc: BaseException | None = None,
    **fields: Any,
) -> None:
    """Log ``event`` with structured fields. Never put email text or addresses in fields."""
    if logger.isEnabledFor(level):
        logger.log(level, event, extra={"fields": fields}, exc_info=exc)


_MAX_CLEAN_DEPTH = 5


def _clean(key: str, value: Any, depth: int = 0) -> Any:
    """Redact and bound a log value. Nested values are cleaned recursively, to a fixed depth."""
    if any(part in key.lower() for part in _SENSITIVE_KEY_PARTS):
        return "[redacted]"
    if isinstance(value, (Mapping, list, tuple, set, frozenset)) and depth >= _MAX_CLEAN_DEPTH:
        return "[nested too deeply]"
    if isinstance(value, Mapping):
        return {str(k): _clean(str(k), v, depth + 1) for k, v in list(value.items())[:50]}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_clean(key, item, depth + 1) for item in list(value)[:50]]
    if isinstance(value, str) and len(value) > MAX_VALUE_CHARS:
        return f"{value[:MAX_VALUE_CHARS]}...(+{len(value) - MAX_VALUE_CHARS} chars)"
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return _clean(key, str(value), depth)


def hint_for(exc: BaseException) -> str | None:
    """A plain-language next step for the failures seen most often."""
    if isinstance(exc, BudgetExceededError):
        return "The token budget for this run is used up. Raise --max-bedrock-tokens, or check why it was so high."
    if isinstance(exc, ModelAccessError):
        return "Check the AWS credentials, the region and the Bedrock model id (--bedrock-model-id, --aws-region)."
    if isinstance(exc, StateError):
        return (
            "The saved state or the mock session cannot be trusted. Restart the mock server and "
            "use a new --state-file, or fix the file path and permissions."
        )
    if isinstance(exc, EmailParseError):
        return "Check that the file exists, is a MIME email with a text part, and has a valid charset."
    if isinstance(exc, ApiError):
        return f"The service answered HTTP {exc.status_code}; compare the request with the API contract."
    if isinstance(exc, ProtocolError):
        return "The service replied with an unexpected shape; compare it with the API contract."
    if isinstance(exc, TransportError):
        text = str(exc).lower()
        if "refused" in text or "urlopen" in text or "timed out" in text:
            return "Is the mock server running and reachable? Start it with: python run_mock_server.py"
        return "A network call failed before a reply arrived; check connectivity, timeouts and the base URL."
    if isinstance(exc, PolicyError):
        return "The request was refused by policy; see the policy_decision and gateway_decision events."
    return None


class JsonFormatter(logging.Formatter):
    def __init__(self, include_traceback: bool = False) -> None:
        super().__init__()
        self.include_traceback = include_traceback

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "component": record.name.removeprefix(f"{ROOT_LOGGER}."),
            "event": record.getMessage(),
        }
        run_id = run_id_var.get()
        if run_id:
            entry["run_id"] = run_id
        fields = getattr(record, "fields", None)
        if isinstance(fields, Mapping):
            for key, value in fields.items():
                entry.setdefault(key, _clean(str(key), value))
        if record.exc_info and record.exc_info[1] is not None:
            error = record.exc_info[1]
            entry.setdefault("error_type", type(error).__name__)
            entry.setdefault("error", _clean("error", str(error)))
            if self.include_traceback:
                entry["traceback"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


def configure_logging(level: str | None = None, log_file: Path | None = None) -> None:
    """Install (or remove) the JSON handler. Safe to call more than once."""
    logger = logging.getLogger(ROOT_LOGGER)
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            logger.removeHandler(handler)
            handler.close()

    name = (level or os.environ.get("EMAIL_AGENT_LOG_LEVEL") or "off").strip().lower()
    if name == "off":
        logger.setLevel(logging.WARNING)
        logger.propagate = True
        return
    if name not in LEVELS:
        raise ValueError(f"Unknown log level '{name}'; use off, debug, info, warning or error")

    target = log_file or (Path(os.environ["EMAIL_AGENT_LOG_FILE"]) if os.environ.get("EMAIL_AGENT_LOG_FILE") else None)
    handler: logging.Handler
    if target is not None:
        try:
            handler = logging.handlers.RotatingFileHandler(
                target, maxBytes=5_000_000, backupCount=3, encoding="utf-8"
            )
        except OSError as exc:
            # A broken log destination must not stop the agent: fall back to stderr.
            print(f"Warning: cannot write log file '{target}': {exc}. Logging to stderr.", file=sys.stderr)
            handler = logging.StreamHandler(sys.stderr)
    else:
        handler = logging.StreamHandler(sys.stderr)
    setattr(handler, _HANDLER_MARK, True)
    handler.setFormatter(JsonFormatter(include_traceback=LEVELS[name] == logging.DEBUG))
    logger.addHandler(handler)
    logger.setLevel(LEVELS[name])
    logger.propagate = False
