from contextlib import closing
import functools
import json
import logging
from pathlib import Path
import sqlite3
from typing import Callable, TypedDict

from ..domain.models import ConfirmedAction
from ..errors import StateError
from ..logging_setup import get_logger, hint_for, log_event

_LOGGER = get_logger("state")


class AgentState(TypedDict):
    fees: dict[str, int]
    active_discounts: dict[str, float]
    confirmed_actions: dict[str, ConfirmedAction]
    processed_ids: list[str]


Snapshot = Callable[[], tuple[str, dict[int, int]]]


def _logged(operation: str):
    """Log a state operation and any StateError it raises (with a hint) before re-raising."""

    def decorator(method):
        @functools.wraps(method)
        def wrapper(self, *args, **kwargs):
            try:
                result = method(self, *args, **kwargs)
            except StateError as exc:
                log_event(_LOGGER, logging.ERROR, f"state_{operation}_failed", error=str(exc),
                          revision=self.revision, hint=hint_for(exc))
                raise
            log_event(_LOGGER, logging.INFO, f"state_{operation}", revision=self.revision,
                      processed_ids=len(self.data["processed_ids"]))
            return result

        return wrapper

    return decorator


class StateStore:
    """Single-user, local mock execution state with a fail-closed pending marker."""

    def __init__(self, path: Path, snapshot: Snapshot) -> None:
        self.path = path
        self.snapshot = snapshot
        self.session_id, fees = snapshot()
        try:
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS state "
                    "(id INTEGER PRIMARY KEY CHECK (id = 1), session_id TEXT NOT NULL, "
                    "payload TEXT NOT NULL, pending INTEGER NOT NULL, revision INTEGER NOT NULL)"
                )
                row = connection.execute(
                    "SELECT session_id, payload, pending, revision FROM state WHERE id = 1"
                ).fetchone()
                if row is None:
                    self.data: AgentState = {
                        "fees": {str(case_id): amount for case_id, amount in fees.items()},
                        "active_discounts": {},
                        "confirmed_actions": {},
                        "processed_ids": [],
                    }
                    self.revision = 0
                    connection.execute(
                        "INSERT INTO state VALUES (1, ?, ?, 0, 0)",
                        (self.session_id, json.dumps(self.data)),
                    )
                else:
                    saved_session, payload, pending, revision = row
                    if saved_session != self.session_id:
                        raise StateError(
                            "Saved state belongs to a different mock-server instance. "
                            "Start with a new state file."
                        )
                    if pending:
                        raise StateError(
                            "A previous operation has an unresolved outcome. "
                            "Do not replay it; restart the mock and use a new state file."
                        )
                    self.data = json.loads(payload)
                    self.revision = revision
                    if self.data["fees"] != {
                        str(case_id): amount for case_id, amount in fees.items()
                    }:
                        raise StateError(
                            "Mock case fees no longer match the saved state; refusing to execute."
                        )
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as exc:
            raise StateError(f"Unable to load execution state '{path}': {exc}") from exc

    @_logged("pending_marked")
    def begin(self) -> None:
        """Mark the operation pending before invoking any mutating endpoint."""
        try:
            with closing(sqlite3.connect(self.path)) as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT session_id, pending, revision FROM state WHERE id = 1"
                ).fetchone()
                if row != (self.session_id, 0, self.revision):
                    raise StateError(
                        "Execution state changed or is pending; refusing to execute."
                    )
                session_id, fees = self.snapshot()
                if session_id != self.session_id or self.data["fees"] != {
                    str(case_id): amount for case_id, amount in fees.items()
                }:
                    raise StateError("Mock server or its case fees changed; refusing to execute.")
                connection.execute("UPDATE state SET pending = 1 WHERE id = 1")
        except (OSError, sqlite3.Error) as exc:
            raise StateError(f"Unable to reserve execution state: {exc}") from exc

    @_logged("committed")
    def finish(
        self,
        active_discounts: dict[int, float],
        confirmed_actions: dict[int, ConfirmedAction],
        processed_ids: set[str],
        expected_fees: dict[int, int],
    ) -> None:
        """Commit confirmed results; leave the pending marker if reconciliation fails."""
        session_id, fees = self.snapshot()
        if session_id != self.session_id or fees != expected_fees:
            raise StateError(
                "Could not reconcile case fees after execution; operation remains pending."
            )
        data: AgentState = {
            "fees": {str(case_id): amount for case_id, amount in fees.items()},
            "active_discounts": {
                str(case_id): multiplier for case_id, multiplier in active_discounts.items()
            },
            "confirmed_actions": {
                str(case_id): action for case_id, action in confirmed_actions.items()
            },
            "processed_ids": sorted(processed_ids),
        }
        try:
            with closing(sqlite3.connect(self.path)) as connection, connection:
                updated = connection.execute(
                    "UPDATE state SET payload = ?, pending = 0, revision = revision + 1 "
                    "WHERE id = 1 AND session_id = ? AND pending = 1 AND revision = ?",
                    (json.dumps(data), self.session_id, self.revision),
                )
                if updated.rowcount != 1:
                    raise StateError("Execution state changed while saving results.")
        except (OSError, sqlite3.Error) as exc:
            raise StateError(f"Unable to save execution state; operation remains pending: {exc}") from exc
        self.data = data
        self.revision += 1
