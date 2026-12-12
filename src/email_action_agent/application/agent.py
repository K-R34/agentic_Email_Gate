import math
import logging
from dataclasses import replace
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

from ..domain.models import (
    AGENT_REPLY_MARKER,
    ChatReply,
    ConfirmedAction,
    ConversationTurn,
    FunctionCall,
    ParsedEmail,
    ProcessOutcome,
    ToolResult,
)
from ..domain.policy import (
    DiscountIntent,
    extract_requests,
    ground_interpretation,
    numbers_in,
    validate_function_calls,
)
from ..errors import (
    AgentError,
    AmbiguousRequestError,
    ApiError,
    ApprovalRequired,
    AuthorizationError,
    ModelAccessError,
    PolicyError,
    ProtocolError,
    TransportError,
)
from ..infrastructure.email_parser import infer_role, parse_email
from ..infrastructure.executor import ToolExecutor
from ..infrastructure.trace import TraceRecorder
from ..logging_setup import get_logger, log_event, run_id_var
from .gateway import ToolGateway, idempotency_key
from .ports import (
    Interpreter,
    LlmClient,
    MemoryStore,
    Notifier,
    ToolGatewayPort,
    TraceSink,
    Translator,
)
from .responses import (
    compose_action_reply,
    compose_independent_replies,
    localize_reply,
    needs_translation,
)

_MOCK_FINAL_FAILURE = "i couldn't process that request."
_FINAL_RESPONSE_ATTEMPTS = 3
_LOGGER = get_logger("agent")
_LOGGABLE_REPLY_STATUSES = frozenset(
    {
        "needs_clarification",
        "needs_approval",
        "rejected",
        "denied",
        "unsupported_request",
        "dry_run",
        "failed",
    }
)


class EmailActionAgent:
    def __init__(
        self,
        client: LlmClient,
        executor: ToolExecutor | None = None,
        state_store: MemoryStore | None = None,
        max_steps: int = 3,
        gateway: ToolGatewayPort | None = None,
        trace: TraceSink | None = None,
        notifier: Notifier | None = None,
        interpreter: Interpreter | None = None,
        translator: Translator | None = None,
        skip_redundant_followup: bool = False,
        max_seconds_per_email: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least one")
        self.max_steps = max_steps
        # Watchdog: calls have their own timeouts, but nothing else bounds how long one email may
        # keep stepping. None means no limit.
        self.max_seconds_per_email = max_seconds_per_email if max_seconds_per_email else None
        self._clock = clock
        self._deadline: float | None = None
        # Saves a paid model call: once every requested case has been attempted, nothing the
        # model could still ask for would be accepted, so asking it again only costs money.
        self.skip_redundant_followup = skip_redundant_followup
        self.trace: TraceSink = trace or TraceRecorder()
        self.notifier = notifier
        # Without an interpreter the English rules in domain.policy read the email.
        self.interpreter = interpreter
        self.translator = translator
        self._language = ""
        self._call_sequence = 0
        self.client = client
        # Convenience wiring for the common case; every dependency above can be replaced.
        self.gateway: ToolGatewayPort = gateway or ToolGateway(
            executor or ToolExecutor(client)  # type: ignore[arg-type]
        )
        self.state_store = state_store
        self.history: list[ConversationTurn] = []
        self.active_discounts: dict[int, float] = (
            {int(case_id): value for case_id, value in state_store.data["active_discounts"].items()}
            if state_store else {}
        )
        self.confirmed_actions: dict[int, ConfirmedAction] = (
            {int(case_id): action for case_id, action in state_store.data["confirmed_actions"].items()}
            if state_store else {}
        )
        self.processed_ids: set[str] = (
            set(state_store.data["processed_ids"]) if state_store else set()
        )

    def process_file(self, path: Path) -> ProcessOutcome:
        run_id_var.set("")  # a failure before the run starts must not carry the previous run id
        message = parse_email(path)
        self._deadline = (
            self._clock() + self.max_seconds_per_email if self.max_seconds_per_email else None
        )
        run_id = self.trace.start_run(message.message_id, message.path)
        try:
            outcome = self._process_message(message)
        except Exception as exc:
            self.trace.count("run_errors")
            self.trace.emit("run_error", error=type(exc).__name__, detail=str(exc))
            raise
        outcome = self._localize(outcome)
        self.trace.finish_run(outcome.status, len(outcome.tool_results))
        log_event(
            _LOGGER,
            logging.INFO if outcome.status in {"succeeded", "context_recorded"} else logging.WARNING,
            "email_outcome",
            status=outcome.status,
            # Replies for these statuses are built from fixed wording and policy messages. The
            # others quote case names returned by the API, which are business data.
            reason=(
                (outcome.reply_english or outcome.reply)
                if outcome.status in _LOGGABLE_REPLY_STATUSES
                else None
            ),
            tool_calls=len(outcome.tool_results),
            language=outcome.language or self._language or None,
        )
        outcome = replace(outcome, run_id=run_id)
        if self.notifier is not None:
            try:
                self.notifier.send(outcome)
            except Exception as exc:
                # The action already happened; a delivery failure must not hide the outcome.
                self.trace.count("notify_failed")
                self.trace.emit("notify_failed", error=type(exc).__name__, detail=str(exc))
        return outcome

    def _localize(self, outcome: ProcessOutcome) -> ProcessOutcome:
        """Reply in the sender's language; any failure keeps the English reply."""
        if self.translator is None or not needs_translation(self._language):
            return outcome
        try:
            translated = localize_reply(self.translator, outcome.reply, self._language)
        except AgentError as exc:
            self.trace.count("translate_failed")
            self.trace.emit("translate_failed", error=type(exc).__name__, detail=str(exc))
            return outcome
        if translated is None:
            self.trace.count("translate_rejected")
            self.trace.emit("translate_rejected", language=self._language)
            return outcome
        return replace(
            outcome,
            reply=f"{translated}\n\n{AGENT_REPLY_MARKER}",
            language=self._language,
            reply_english=outcome.reply,
        )

    def _interpret(self, text: str) -> tuple[DiscountIntent, ...]:
        if self.interpreter is None:
            return extract_requests(text)
        if not numbers_in(text):
            # Every number must be backed by digits in the email, so none means no request:
            # answer without a model call.
            self.trace.count("interpretation_skipped")
            return ()
        interpretation = self.interpreter.interpret(text)
        self._language = interpretation.language
        self.trace.emit(
            "interpretation",
            language=interpretation.language,
            requests=len(interpretation.requests),
            is_correction=interpretation.is_correction,
        )
        intents = ground_interpretation(text, interpretation)
        self._compare_with_rules(text, intents)
        return intents

    def _compare_with_rules(self, text: str, intents: tuple[DiscountIntent, ...]) -> None:
        """Differential check: where the English rules also read the email, the two readings
        should agree. A mismatch changes nothing (the grounded reading still has to pass policy)
        but is a signal that the model's behaviour may have shifted."""
        try:
            baseline = extract_requests(text)
        except PolicyError:
            return
        if not baseline:
            return
        rules = {(item.case_id, round(item.percent, 6)) for item in baseline}
        model = {(item.case_id, round(item.percent, 6)) for item in intents}
        if rules != model:
            self.trace.count("interpretation_mismatch")
            log_event(_LOGGER, logging.WARNING, "interpretation_mismatch",
                      rules=sorted(rules), model=sorted(model),
                      hint="The English rules and the model read this email differently.")

    def _process_message(self, message: ParsedEmail) -> ProcessOutcome:
        self._language = ""
        if not self.history and message.quoted_history:
            self.history.extend(message.quoted_history)
        role = infer_role(message.body)
        if role == "model":
            self._record_model_turn(message.body)
            return ProcessOutcome(
                email_path=message.path,
                role=role,
                status="context_recorded",
                reply=message.body,
            )

        self.history.append(ConversationTurn("user", message.body))
        if message.message_id and message.message_id in self.processed_ids:
            return self._finish_without_action(message.path, "This message was already executed")
        try:
            intents = self._interpret(message.body)
        except PolicyError as exc:
            return self._finish_without_action(message.path, str(exc))
        except ModelAccessError:
            raise  # retrying cannot help; the run stops instead of repeating the failure
        except AgentError as exc:
            return self._finish_without_action(message.path, f"The email could not be interpreted: {exc}")
        if not intents:
            return self._finish_needs_clarification(
                message.path,
                "I could not find a case number and a percentage in your email. "
                "Please restate it, for example: discount case 123 by 20%",
            )

        if self._out_of_time():
            return self._finish_deadline(message.path, role)

        started = time.perf_counter()
        try:
            model_reply = self.client.chat(self.history, prompt=message.body)
        except (TransportError, ApiError, ProtocolError) as exc:
            # Nothing has run yet, so this email can fail on its own without stopping the batch.
            self.trace.count("model_errors")
            self.trace.emit("model_error", error=type(exc).__name__, detail=str(exc))
            return self._finish_model_unavailable(message.path, role, exc)
        self._trace_model("prompt", model_reply, started)
        if not model_reply.function_calls:
            response = model_reply.response.strip()
            if not response:
                response = "The mock returned no actionable response after the retry limit; no change was made."
            self._record_model_turn(response)
            return ProcessOutcome(
                email_path=message.path,
                role=role,
                status="failed",
                reply=response,
                model_response=model_reply.response,
            )

        return self._act_on_model_reply(message, role, intents, model_reply)

    def _act_on_model_reply(
        self,
        message: ParsedEmail,
        role: str,
        intents: tuple[DiscountIntent, ...],
        model_reply: ChatReply,
    ) -> ProcessOutcome:
        """Bounded think-act-observe loop: validate, execute, feed results back, repeat."""
        results: list[ToolResult] = []
        attempted: set[int] = set()
        final_response = model_reply.response
        notes: list[str] = []
        approval_keys: list[str] = []
        reply = model_reply
        for step in range(self.max_steps):
            if self._out_of_time():
                self.trace.count("deadline_exceeded")
                self.trace.emit("deadline_exceeded", step=step)
                if not results:
                    return self._finish_deadline(message.path, role)
                notes.append("The time budget for this email ran out; further steps were not run.")
                break
            try:
                calls, sequential = validate_function_calls(
                    [call.as_payload() for call in reply.function_calls],
                    message.body,
                    self._eligible_discounts(message)
                    if intents[0].is_correction
                    else self.active_discounts,
                    attempted,
                    requests=intents,
                )
            except AmbiguousRequestError as exc:
                self._trace_policy(step, accepted=False, reason=str(exc), kind="ambiguous")
                if not results:
                    return self._finish_needs_clarification(
                        message.path,
                        "More than one earlier discount could be reversed "
                        f"(cases {', '.join(map(str, exc.candidates))}). "
                        "Please say which one you want to undo",
                    )
                notes.append(f"A further model request was rejected and ignored: {exc}.")
                break
            except PolicyError as exc:
                self._trace_policy(step, accepted=False, reason=str(exc), kind="rejected")
                if not results:
                    return self._finish_rejected(message.path, str(exc), reply.response)
                notes.append(f"A further model request was rejected and ignored: {exc}.")
                break

            self._trace_policy(step, accepted=True, calls=len(calls))
            key_scope = message.message_id or message.path
            calls = tuple(
                replace(call, call_id=self._new_call_id(), idempotency_key=idempotency_key(key_scope, call))
                for call in calls
            )
            try:
                self.gateway.authorize(
                    calls,
                    message.sender,
                    already_executed=len(results),
                    message_id=message.message_id or message.path,
                )
            except ApprovalRequired as exc:
                self.trace.count("approvals_required")
                self.trace.emit("gateway_decision", step=step, decision="approval_required", keys=exc.keys)
                approval_keys.extend(exc.keys)
                if not results:
                    return self._finish_needs_approval(message.path, str(exc), tuple(approval_keys))
                notes.append(f"A further step needs approval and was not run: {exc}.")
                break
            except AuthorizationError as exc:
                self.trace.count("gateway_denials")
                self.trace.emit("gateway_decision", step=step, decision="denied", reason=str(exc))
                if not results:
                    return self._finish_denied(message.path, str(exc))
                notes.append(f"A further step was refused and not run: {exc}.")
                break
            self.trace.emit(
                "gateway_decision",
                step=step,
                decision="dry_run" if self.gateway.dry_run else "authorized",
                call_ids=[call.call_id for call in calls],
            )
            if self.gateway.dry_run:
                return self._finish_dry_run(message.path, calls)
            if self.state_store:
                if not message.message_id:
                    return self._finish_without_action(message.path, "Email has no Message-ID")
                self.state_store.begin()
            step_results = self.gateway.execute(calls, sequential=sequential)
            self._trace_tools(step, step_results)
            results.extend(step_results)
            attempted.update(call.params["id"] for call in calls)
            self._record_successful_actions(step_results, message)
            step_succeeded = all(result.succeeded for result in step_results)
            if self.state_store and step_succeeded:
                expected_fees = {
                    int(case_id): fees for case_id, fees in self.state_store.data["fees"].items()
                }
                for result in step_results:
                    if result.data is None:
                        raise AgentError("Successful tool result has no case data; operation remains pending.")
                    expected_fees[int(result.data["id"])] = int(result.data["fees"])
                self.processed_ids.add(message.message_id)
                self.state_store.finish(
                    self.active_discounts, self.confirmed_actions, self.processed_ids, expected_fees
                )

            if self.skip_redundant_followup and (
                not step_succeeded or all(intent.case_id in attempted for intent in intents)
            ):
                self.trace.count("followup_skipped")
                break
            if self._out_of_time():
                self.trace.count("deadline_exceeded")
                self.trace.emit("deadline_exceeded", step=step)
                notes.append("The time budget for this email ran out; further steps were not run.")
                break
            started = time.perf_counter()
            reply, final_response = self._request_model_followup(
                [result.as_function_result() for result in results]
            )
            if reply is not None:
                self._trace_model("followup", reply, started)
            if reply is None or not reply.function_calls or not step_succeeded:
                break
            if step + 1 == self.max_steps:
                self.trace.count("step_limit_reached")
                notes.append(
                    f"The model asked for more actions after the {self.max_steps}-step limit; "
                    "they were not run."
                )

        status, text = self._compose_reply(intents, results)
        if self.state_store and not all(result.succeeded for result in results):
            text += " Execution state remains pending; do not replay without resetting the mock."
        text = " ".join([text, *notes])
        self._record_model_turn(text)
        return ProcessOutcome(
            email_path=message.path,
            role=role,
            status=status,
            reply=text,
            tool_results=tuple(results),
            model_response=final_response,
            approval_keys=tuple(approval_keys),
        )

    @staticmethod
    def _compose_reply(
        intents: tuple[DiscountIntent, ...], results: Sequence[ToolResult]
    ) -> tuple[str, str]:
        if intents[0].is_correction:
            return compose_action_reply(intents[0], results)
        attempted = {int(result.call.params["id"]) for result in results}
        done = [intent for intent in intents if intent.case_id in attempted]
        missing = [intent.case_id for intent in intents if intent.case_id not in attempted]
        status, text = compose_independent_replies(done, results)
        if missing:
            text += " " + " ".join(
                f"No change was made for case {case_id}; it was not requested by the model."
                for case_id in missing
            )
            if status == "succeeded":
                status = "partial_success"
        return status, text

    def _trace_model(self, kind: str, reply: ChatReply, started: float) -> None:
        empty = not reply.function_calls and not reply.response.strip()
        self.trace.count("model_calls")
        self.trace.count("model_retries", reply.attempts - 1)
        if empty:
            self.trace.count("model_empty_responses")
        self.trace.emit(
            "model_response",
            kind=kind,
            calls=len(reply.function_calls),
            empty=empty,
            attempts=reply.attempts,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )

    def _trace_policy(self, step: int, *, accepted: bool, **fields: object) -> None:
        self.trace.count("policy_accepted" if accepted else "policy_rejected")
        self.trace.emit("policy_decision", step=step, accepted=accepted, **fields)

    def _trace_tools(self, step: int, results: Sequence[ToolResult]) -> None:
        for result in results:
            outcome = (
                "succeeded" if result.succeeded else "skipped" if result.skipped else "failed"
            )
            self.trace.count("tool_calls")
            self.trace.count(f"tool_{outcome}")
            self.trace.count("tool_retries", max(result.attempts - 1, 0))
            if result.outcome_unknown:
                self.trace.count("tool_outcome_unknown")
            self.trace.emit(
                "tool_call",
                step=step,
                call_id=result.call.call_id,
                tool=result.call.name,
                params=dict(result.call.params),
                outcome=outcome,
                attempts=result.attempts,
                latency_ms=result.latency_ms,
                outcome_unknown=result.outcome_unknown,
                idempotency_key=result.call.idempotency_key[:12],
                error=result.error,
            )

    def _out_of_time(self) -> bool:
        return self._deadline is not None and self._clock() >= self._deadline

    def _finish_deadline(self, path: str, role: str) -> ProcessOutcome:
        self.trace.count("deadline_exceeded")
        reply = (
            "No action was taken because the time budget for this email "
            f"({self.max_seconds_per_email:g} seconds) ran out."
        )
        self._record_model_turn(reply)
        return ProcessOutcome(path, role, "failed", reply)

    def _finish_model_unavailable(self, path: str, role: str, exc: AgentError) -> ProcessOutcome:
        reply = f"No action was taken because the language model was unavailable: {exc}."
        self._record_model_turn(reply)
        return ProcessOutcome(path, role, "failed", reply)

    def _finish_needs_clarification(self, path: str, question: str) -> ProcessOutcome:
        reply = f"No action was taken. {question}."
        self._record_model_turn(reply)
        return ProcessOutcome(path, "user", "needs_clarification", reply)

    def _finish_needs_approval(
        self, path: str, reason: str, keys: tuple[str, ...]
    ) -> ProcessOutcome:
        reply = f"No action was taken yet. {reason}."
        self._record_model_turn(reply)
        return ProcessOutcome(path, "user", "needs_approval", reply, approval_keys=keys)

    def _finish_denied(self, path: str, reason: str) -> ProcessOutcome:
        reply = f"No action was taken because the request was not authorized: {reason}."
        self._record_model_turn(reply)
        return ProcessOutcome(path, "user", "denied", reply)

    def _finish_dry_run(self, path: str, calls: Sequence[FunctionCall]) -> ProcessOutcome:
        planned = "; ".join(
            f"{call.name}(id={call.params['id']}, percentage={call.params['percentage']:g})"
            for call in calls
        )
        reply = f"Dry run: no action was taken. Validated calls that would run: {planned}."
        self._record_model_turn(reply)
        return ProcessOutcome(path, "user", "dry_run", reply)

    def _new_call_id(self) -> str:
        self._call_sequence += 1
        return f"call-{self._call_sequence:04d}"

    def _finish_without_action(self, path: str, reason: str) -> ProcessOutcome:
        reply = f"No action was taken: {reason}."
        self._record_model_turn(reply)
        return ProcessOutcome(path, "user", "unsupported_request", reply)

    def _finish_rejected(
        self, path: str, reason: str, initial_model_response: str
    ) -> ProcessOutcome:
        error_result = {"error": f"Rejected by execution policy: {reason}"}
        _, final_response = self._request_model_followup([error_result])
        reply = f"No action was taken because the proposed function calls were rejected: {reason}."
        self._record_model_turn(reply)
        return ProcessOutcome(
            email_path=path,
            role="user",
            status="rejected",
            reply=reply,
            model_response=final_response or initial_model_response,
        )

    def _request_model_followup(
        self, function_results: Sequence[Mapping[str, Any]]
    ) -> tuple[ChatReply | None, str]:
        """Return the model's next turn and its text; never executes anything."""
        try:
            # Only the model request is repeated; no tool call is executed again.
            reply = ChatReply((), "")
            for attempt in range(_FINAL_RESPONSE_ATTEMPTS):
                reply = self.client.chat(self.history, function_results=function_results)
                if (
                    reply.function_calls
                    or reply.response.strip().casefold() != _MOCK_FINAL_FAILURE
                ):
                    break
                if attempt + 1 < _FINAL_RESPONSE_ATTEMPTS:
                    time.sleep(0.05 * (attempt + 1))
            if not reply.function_calls and not reply.response.strip():
                return reply, "Final mock response was empty after the retry limit."
            return reply, reply.response
        except AgentError as exc:
            return None, f"Final mock response unavailable: {exc}"

    def _record_model_turn(self, text: str) -> None:
        if self.history and self.history[-1].role == "model":
            self.history[-1] = ConversationTurn("model", text)
        else:
            self.history.append(ConversationTurn("model", text))

    def _eligible_discounts(self, message: ParsedEmail) -> dict[int, float]:
        previous_user_texts = {turn.text for turn in self.history[:-1] if turn.role == "user"}
        references = set(message.references)
        if message.in_reply_to:
            references.add(message.in_reply_to)
        return {
            case_id: multiplier
            for case_id, multiplier in self.active_discounts.items()
            if case_id in self.confirmed_actions
            and self.confirmed_actions[case_id]["message_id"] in references
            and self.confirmed_actions[case_id]["sender"] == message.sender.casefold()
            and self.confirmed_actions[case_id]["text"] in previous_user_texts
        }

    def _record_successful_actions(
        self, results: tuple[ToolResult, ...], message: ParsedEmail
    ) -> None:
        for result in results:
            if not result.succeeded:
                continue
            case_id = int(result.call.params["id"])
            multiplier = float(result.call.params["percentage"])
            previous = self.active_discounts.get(case_id, 1.0)
            combined = previous * multiplier
            if math.isclose(combined, 1.0, rel_tol=0, abs_tol=1e-9):
                self.active_discounts.pop(case_id, None)
                self.confirmed_actions.pop(case_id, None)
            elif combined < 1.0:
                self.active_discounts[case_id] = combined
                self.confirmed_actions[case_id] = {
                    "message_id": message.message_id,
                    "sender": message.sender.casefold(),
                    "text": message.body,
                }
            else:
                self.active_discounts.pop(case_id, None)
                self.confirmed_actions.pop(case_id, None)
