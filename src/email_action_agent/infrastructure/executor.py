from concurrent.futures import ThreadPoolExecutor, as_completed
import contextvars
from dataclasses import replace
import logging
import random
import time
from typing import Protocol, Sequence

from ..domain.models import FunctionCall, ToolResult
from ..errors import ApiError, ProtocolError, TransportError
from ..logging_setup import get_logger, log_event

_LOGGER = get_logger("executor")
_RETRYABLE_STATUSES = frozenset({429, 504})


class ToolClient(Protocol):
    def execute_tool(self, function_call: FunctionCall) -> dict[str, object]:
        ...


class ToolExecutor:
    def __init__(
        self,
        client: ToolClient,
        max_workers: int = 4,
        max_504_retries: int = 2,
    ) -> None:
        if max_workers < 1 or max_504_retries < 0:
            raise ValueError("max_workers must be positive and max_504_retries nonnegative")
        self.client = client
        self.max_workers = max_workers
        self.max_504_retries = max_504_retries

    def execute(
        self, calls: Sequence[FunctionCall], *, sequential: bool = False
    ) -> tuple[ToolResult, ...]:
        if sequential:
            results: list[ToolResult] = []
            for index, call in enumerate(calls):
                result = self._execute_one(call)
                results.append(result)
                if not result.succeeded:
                    results.extend(
                        ToolResult(
                            pending_call,
                            error="Not executed because an earlier correction step failed",
                            skipped=True,
                            attempts=0,
                        )
                        for pending_call in calls[index + 1 :]
                    )
                    break
            return tuple(results)

        indexed_results: list[ToolResult | None] = [None] * len(calls)
        with ThreadPoolExecutor(max_workers=min(self.max_workers, max(1, len(calls)))) as pool:
            futures = {
                # Each worker runs in a copy of this context so its log lines keep the run id.
                pool.submit(contextvars.copy_context().run, self._execute_one, call): index
                for index, call in enumerate(calls)
            }
            for future in as_completed(futures):
                index = futures[future]
                indexed_results[index] = future.result()
        return tuple(result for result in indexed_results if result is not None)

    def _execute_one(self, call: FunctionCall) -> ToolResult:
        started = time.perf_counter()
        result, attempts = self._attempt(call)
        return replace(
            result,
            attempts=attempts,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )

    def _attempt(self, call: FunctionCall) -> tuple[ToolResult, int]:
        for attempt in range(self.max_504_retries + 1):
            try:
                data = self.client.execute_tool(call)
            except ApiError as exc:
                # 429: the server declined the request, so it is safe to ask again later.
                # 504: retried only because the mock fails before it changes anything.
                if exc.status_code in _RETRYABLE_STATUSES and attempt < self.max_504_retries:
                    log_event(
                        _LOGGER, logging.WARNING, f"tool_retry_{exc.status_code}",
                        tool=call.name, call_id=call.call_id, attempt=attempt + 1,
                        max_retries=self.max_504_retries, retry_after=exc.retry_after,
                        idempotency_key=call.idempotency_key[:12],
                    )
                    delay = random.uniform(0, min(0.05 * (2**attempt), 0.5))
                    time.sleep(max(delay, exc.retry_after or 0.0))
                    continue
                return (
                    ToolResult(
                        call,
                        error=f"HTTP {exc.status_code}: {exc}",
                        outcome_unknown=exc.status_code >= 500 and exc.status_code != 504,
                    ),
                    attempt + 1,
                )
            except (ProtocolError, TransportError) as exc:
                return ToolResult(call, error=str(exc), outcome_unknown=True), attempt + 1

            if "error" in data:
                error = data.get("error")
                return ToolResult(call, error=str(error)), attempt + 1
            return ToolResult(call, data=data), attempt + 1
        return (
            ToolResult(call, error="Gateway timeout retry limit reached"),
            self.max_504_retries + 1,
        )
