"""Structured run traces and counters for agent observability (no email bodies are logged).

Every trace event is also sent to the ``email_action_agent.trace`` logger, so the JSON-lines
log and the trace file tell the same story.
"""

from collections import Counter
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable
import uuid

from ..logging_setup import get_logger, log_event, run_id_var

_LOGGER = get_logger("trace")
_EVENT_LEVELS = {
    "run_error": logging.ERROR,
    "model_error": logging.WARNING,
    "notify_failed": logging.WARNING,
    "translate_failed": logging.WARNING,
    "translate_rejected": logging.WARNING,
}


def _level_for(event: str, fields: dict[str, Any]) -> int:
    if event in _EVENT_LEVELS:
        return _EVENT_LEVELS[event]
    if event == "policy_decision" and not fields.get("accepted", True):
        return logging.WARNING
    if event == "gateway_decision" and fields.get("decision") in {"denied", "approval_required"}:
        return logging.WARNING
    if event == "model_response" and fields.get("empty"):
        return logging.WARNING
    if event == "tool_call":
        if fields.get("outcome_unknown"):
            return logging.ERROR
        if fields.get("outcome") != "succeeded":
            return logging.WARNING
    return logging.INFO


class TraceRecorder:
    """Records ordered events per run, keeps counters, and optionally appends JSON lines."""

    def __init__(self, path: Path | None = None, clock: Callable[[], float] = time.time) -> None:
        self.path = path
        self._clock = clock
        self._lock = threading.Lock()
        self.events: list[dict[str, Any]] = []
        self.counters: Counter[str] = Counter()
        self.run_id = ""
        self._run_started = 0.0

    def start_run(self, message_id: str, email_path: str) -> str:
        self.run_id = uuid.uuid4().hex[:12]
        run_id_var.set(self.run_id)
        self._run_started = time.perf_counter()
        self.count("messages_received")
        self.emit("run_started", message_id=message_id, email=email_path)
        return self.run_id

    def finish_run(self, status: str, steps: int) -> None:
        self.count(f"outcome_{status}")
        self.emit(
            "run_finished",
            status=status,
            tool_calls=steps,
            duration_ms=round((time.perf_counter() - self._run_started) * 1000, 1),
        )

    def count(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self.counters[name] += amount

    def emit(self, event: str, **fields: Any) -> None:
        record = {"ts": round(self._clock(), 3), "run_id": self.run_id, "event": event, **fields}
        with self._lock:
            self.events.append(record)
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        log_event(_LOGGER, _level_for(event, fields), event, **fields)

    def summary(self) -> dict[str, Any]:
        counters = dict(self.counters)
        proposals = counters.get("policy_accepted", 0) + counters.get("policy_rejected", 0)
        tools = counters.get("tool_calls", 0)
        return {
            **counters,
            "policy_rejection_rate": (
                round(counters.get("policy_rejected", 0) / proposals, 3) if proposals else None
            ),
            "tool_call_success_rate": (
                round(counters.get("tool_succeeded", 0) / tools, 3) if tools else None
            ),
        }

    def emit_summary(self) -> None:
        self.run_id = ""
        run_id_var.set("")
        self.emit("metrics_summary", **self.summary())
