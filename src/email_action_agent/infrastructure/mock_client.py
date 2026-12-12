import json
import logging
import random
import time
from dataclasses import replace
from typing import Any, Mapping, Protocol, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen

from ..domain.models import ChatReply, ConversationTurn, FunctionCall
from ..errors import ApiError, ProtocolError, StateError, TransportError
from ..logging_setup import get_logger, hint_for, log_event

_LOGGER = get_logger("api")


class JsonTransport(Protocol):
    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        timeout: float,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        ...


_MAX_RETRY_AFTER_SECONDS = 5.0


def _retry_after(raw: str | None) -> float | None:
    """Seconds from a Retry-After header, bounded so a server cannot make us wait long."""
    try:
        seconds = float(raw) if raw is not None else None
    except ValueError:
        return None  # an HTTP-date form is ignored; the normal backoff applies
    if seconds is None or seconds != seconds or seconds < 0:
        return None
    return min(seconds, _MAX_RETRY_AFTER_SECONDS)


class UrllibJsonTransport:
    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        timeout: float,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        data = json.dumps(payload).encode("utf-8")
        request = Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", **(headers or {})},
            method="POST",
        )
        parts = urlsplit(url)
        where = {"host": parts.hostname, "port": parts.port, "path": parts.path, "request_bytes": len(data)}
        started = time.perf_counter()

        def elapsed() -> float:
            return round((time.perf_counter() - started) * 1000, 1)

        try:
            with urlopen(request, timeout=timeout) as response:
                body = response.read()
                status = response.status
        except HTTPError as exc:
            body = exc.read()
            message = _error_message(body) or f"HTTP {exc.code}"
            error = ApiError(exc.code, message, retry_after=_retry_after(exc.headers.get("Retry-After")))
            log_event(_LOGGER, logging.WARNING, "http_error", **where, status=exc.code,
                      latency_ms=elapsed(), response_bytes=len(body), server_message=message,
                      retry_after=error.retry_after, hint=hint_for(error))
            raise error from exc
        except (URLError, TimeoutError, OSError) as exc:
            error = TransportError(f"Request to {url} failed: {exc}")
            log_event(_LOGGER, logging.WARNING, "http_unreachable", **where, latency_ms=elapsed(),
                      error_type=type(exc).__name__, error=str(exc), hint=hint_for(error))
            raise error from exc

        try:
            result = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            error = ProtocolError(f"Endpoint {url} returned invalid JSON")
            log_event(_LOGGER, logging.ERROR, "http_invalid_json", **where, status=status,
                      latency_ms=elapsed(), response_bytes=len(body), hint=hint_for(error))
            raise error from exc
        log_event(_LOGGER, logging.DEBUG, "http_ok", **where, status=status, latency_ms=elapsed(),
                  response_bytes=len(body))
        return result


class MockApiClient:
    def __init__(
        self,
        base_url: str = "http://localhost:5000",
        timeout: float = 5.0,
        max_chat_attempts: int = 3,
        transport: JsonTransport | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_chat_attempts < 1:
            raise ValueError("max_chat_attempts must be at least one")
        self.base_url = base_url.rstrip("/") + "/"
        self.timeout = timeout
        self.max_chat_attempts = max_chat_attempts
        self.transport = transport or UrllibJsonTransport()

    def server_snapshot(self) -> tuple[str, dict[int, int]]:
        parsed_url = urlsplit(self.base_url)
        if parsed_url.scheme != "http" or parsed_url.hostname not in {
            "localhost", "127.0.0.1", "::1"
        } or parsed_url.username is not None:
            raise StateError("Persistent state is supported only with a local mock server.")
        url = urljoin(self.base_url, "agent-state")
        try:
            with urlopen(url, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StateError(
                "Cannot verify the mock session. Start it with python run_mock_server.py "
                f"and retry: {exc}"
            ) from exc
        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("instance_id"), str)
            or not payload["instance_id"]
            or not isinstance(payload.get("fees"), dict)
        ):
            raise StateError("Mock session endpoint returned an invalid response.")
        fees: dict[int, int] = {}
        for case_id, amount in payload["fees"].items():
            if (
                not isinstance(case_id, str)
                or not case_id.isdecimal()
                or len(case_id) > 12  # int() refuses very long digit strings
                or isinstance(amount, bool)
                or not isinstance(amount, int)
            ):
                raise StateError("Mock session endpoint returned invalid case fees.")
            fees[int(case_id)] = amount
        return payload["instance_id"], fees

    def chat(
        self,
        content: list[ConversationTurn],
        *,
        prompt: str | None = None,
        function_results: Sequence[Mapping[str, Any]] | None = None,
    ) -> ChatReply:
        payload: dict[str, Any] = {"content": [turn.as_payload() for turn in content]}
        if prompt is not None:
            payload["prompt"] = prompt
        if function_results is not None:
            payload["function_results"] = [dict(result) for result in function_results]

        for attempt in range(self.max_chat_attempts):
            try:
                reply = self._parse_chat_reply(
                    self.transport.post_json(
                        urljoin(self.base_url, "chat"), payload, self.timeout
                    )
                )
            except ApiError as exc:
                # 429 means the server declined the request, so asking again later is safe.
                retryable = exc.status_code == 429 or exc.status_code >= 500
                if not retryable or attempt + 1 == self.max_chat_attempts:
                    raise
                self._log_retry(attempt, exc)
                _backoff(attempt, exc.retry_after)
                continue
            except TransportError as exc:
                if attempt + 1 == self.max_chat_attempts:
                    raise
                self._log_retry(attempt, exc)
                _backoff(attempt)
                continue
            except ProtocolError as exc:
                if attempt + 1 == self.max_chat_attempts:
                    raise
                self._log_retry(attempt, exc)
                _backoff(attempt)
                continue

            if not reply.function_calls and not reply.response.strip():
                if attempt + 1 == self.max_chat_attempts:
                    return replace(reply, attempts=attempt + 1)
                log_event(_LOGGER, logging.WARNING, "chat_retry", attempt=attempt + 1,
                          max_attempts=self.max_chat_attempts, reason="empty response")
                _backoff(attempt)
                continue
            return replace(reply, attempts=attempt + 1)
        raise AssertionError("unreachable chat retry state")

    def _log_retry(self, attempt: int, exc: Exception) -> None:
        log_event(_LOGGER, logging.WARNING, "chat_retry", attempt=attempt + 1,
                  max_attempts=self.max_chat_attempts, reason=type(exc).__name__)

    def execute_tool(self, function_call: FunctionCall) -> dict[str, Any]:
        url = urljoin(self.base_url, f"function/{function_call.name}")
        if function_call.idempotency_key:
            # Standard header for a safe retry of a POST. A server that ignores it (the mock does)
            # gives no such protection, so the executor still never retries an unknown outcome.
            result = self.transport.post_json(
                url, dict(function_call.params), self.timeout,
                headers={"Idempotency-Key": function_call.idempotency_key},
            )
        else:
            result = self.transport.post_json(url, dict(function_call.params), self.timeout)
        if not isinstance(result, dict):
            raise ProtocolError("Function endpoint returned a non-object JSON result")
        if "error" not in result and (
            isinstance(result.get("id"), bool)
            or not isinstance(result.get("id"), int)
            or not isinstance(result.get("name"), str)
            or isinstance(result.get("fees"), bool)
            or not isinstance(result.get("fees"), int)
        ):
            raise ProtocolError("Function endpoint returned an incomplete case result")
        return result

    @staticmethod
    def _parse_chat_reply(payload: Any) -> ChatReply:
        if not isinstance(payload, dict):
            raise ProtocolError("Chat endpoint returned a non-object JSON response")
        raw_calls = payload.get("function_calls")
        response = payload.get("response")
        if not isinstance(raw_calls, list) or not isinstance(response, str):
            raise ProtocolError("Chat response must include function_calls and response")
        calls: list[FunctionCall] = []
        for raw_call in raw_calls:
            if (
                not isinstance(raw_call, dict)
                or not isinstance(raw_call.get("function"), str)
                or not isinstance(raw_call.get("params"), dict)
            ):
                raise ProtocolError("Chat response contains a malformed function call")
            calls.append(FunctionCall(raw_call["function"], raw_call["params"]))
        return ChatReply(tuple(calls), response)


def _error_message(body: bytes) -> str:
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return ""
    if isinstance(payload, dict) and isinstance(payload.get("error"), str):
        return payload["error"]
    return ""


def _backoff(attempt: int, floor: float | None = None) -> None:
    """Sleep before a retry: full jitter on an exponential ceiling, so retries do not all land
    together, but never less than the wait the server asked for (Retry-After)."""
    delay = random.uniform(0, min(0.05 * (2**attempt), 0.5))
    time.sleep(max(delay, floor or 0.0))
