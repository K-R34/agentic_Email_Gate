import argparse
import json
import logging
import os
from pathlib import Path
import platform
import signal
import sys
from typing import Any, Sequence
from urllib.parse import urlsplit

from .application.agent import EmailActionAgent
from .application.gateway import GatewayPolicy, ToolGateway
from .domain.models import ProcessOutcome
from .errors import AgentError, EmailParseError
from .infrastructure.bedrock_client import PROMPT_FINGERPRINTS, BedrockClient
from .infrastructure.executor import ToolExecutor
from .infrastructure.mock_client import MockApiClient
from .infrastructure.trace import TraceRecorder
from .infrastructure.state_store import StateStore
from .logging_setup import configure_logging, get_logger, hint_for, log_event, run_id_var

_LOGGER = get_logger("cli")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Process the supplied email fixtures using the local mock API."
    )
    parser.add_argument(
        "--email",
        nargs="+",
        required=True,
        type=Path,
        help="Email fixture file(s), in conversation order",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:5000",
        help="Mock server base URL (default: http://localhost:5000)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="HTTP timeout in seconds (default: 5)",
    )
    parser.add_argument(
        "--llm",
        choices=("mock", "bedrock"),
        default="mock",
        help=(
            "Model that reads the emails: the English-only mock server (default) or Amazon "
            "Bedrock, which understands any language and replies in the sender's language"
        ),
    )
    parser.add_argument(
        "--bedrock-model-id",
        default=os.environ.get("BEDROCK_MODEL_ID"),
        help="Bedrock model or inference-profile id (default: $BEDROCK_MODEL_ID)",
    )
    parser.add_argument(
        "--bedrock-small-model-id",
        default=os.environ.get("BEDROCK_SMALL_MODEL_ID"),
        help=(
            "Optional cheaper model for the short interpret and translate calls "
            "(default: $BEDROCK_SMALL_MODEL_ID, else the main model)"
        ),
    )
    parser.add_argument(
        "--aws-region",
        default=os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION"),
        help="AWS region for Bedrock (default: $AWS_REGION)",
    )
    parser.add_argument(
        "--max-chat-attempts",
        type=int,
        default=3,
        help="Maximum mock chat attempts (default: 3)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=3,
        help="Maximum think-act-observe steps per email (default: 3)",
    )
    parser.add_argument(
        "--allowed-sender",
        action="append",
        default=None,
        metavar="ADDRESS",
        help="Only act on email from this address (repeatable; default: any sender)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the model's calls but do not execute them",
    )
    parser.add_argument(
        "--kill-switch-file",
        type=Path,
        help="Refuse all actions while this file exists (checked before every step)",
    )
    parser.add_argument(
        "--approval-threshold",
        type=float,
        default=50.0,
        help="Discounts deeper than this percentage need approval (default: 50)",
    )
    parser.add_argument(
        "--approve",
        action="append",
        default=[],
        metavar="KEY",
        help="Approval key printed for a pending operation (repeatable)",
    )
    parser.add_argument(
        "--email-timeout",
        type=float,
        default=120.0,
        help="Maximum seconds one email may keep working before further steps are skipped; 0 disables (default: 120)",
    )
    parser.add_argument(
        "--max-bedrock-tokens",
        type=int,
        default=500_000,
        help="Token budget (input plus output) for the whole run with --llm bedrock; 0 disables (default: 500000)",
    )
    parser.add_argument(
        "--bedrock-guardrail-id",
        default=os.environ.get("BEDROCK_GUARDRAIL_ID"),
        help="Optional Bedrock Guardrail id, applied to every model call (needs --bedrock-guardrail-version)",
    )
    parser.add_argument(
        "--bedrock-guardrail-version",
        default=os.environ.get("BEDROCK_GUARDRAIL_VERSION"),
        help="Version of the Bedrock Guardrail (or $BEDROCK_GUARDRAIL_VERSION)",
    )
    parser.add_argument(
        "--log-level",
        choices=("off", "error", "warning", "info", "debug"),
        default=None,
        help=(
            "Write structured JSON-lines logs (API calls, parsing, model calls, state, policy "
            "decisions) to stderr or --log-file. Default: off (or $EMAIL_AGENT_LOG_LEVEL)"
        ),
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Write logs to this rotating file instead of stderr (or $EMAIL_AGENT_LOG_FILE)",
    )
    parser.add_argument(
        "--trace-file",
        type=Path,
        help="Append a JSON-lines trace of model, policy, gateway and tool events (no email text)",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        help="Optional SQLite execution record for separate runs against the same mock session",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_id_var.set("")
    try:
        configure_logging(args.log_level, args.log_file)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.llm == "bedrock" and not args.bedrock_model_id:
        print("Error: --llm bedrock needs --bedrock-model-id or $BEDROCK_MODEL_ID", file=sys.stderr)
        return 1
    if bool(args.bedrock_guardrail_id) != bool(args.bedrock_guardrail_version):
        print("Error: a guardrail needs both --bedrock-guardrail-id and --bedrock-guardrail-version", file=sys.stderr)
        return 1
    if args.email_timeout < 0 or args.max_bedrock_tokens < 0:
        print("Error: --email-timeout and --max-bedrock-tokens cannot be negative", file=sys.stderr)
        return 1
    log_event(
        _LOGGER, logging.INFO, "run_configured",
        llm=args.llm, base_url_host=urlsplit(args.base_url).netloc.rpartition("@")[2],
        emails=len(args.email), max_steps=args.max_steps, dry_run=args.dry_run,
        approval_threshold=args.approval_threshold, allowed_senders=len(args.allowed_sender or []),
        state_file=bool(args.state_file), kill_switch=bool(args.kill_switch_file),
        bedrock_model=args.bedrock_model_id if args.llm == "bedrock" else None,
        aws_region=args.aws_region if args.llm == "bedrock" else None,
        python=platform.python_version(), email_timeout=args.email_timeout,
        token_budget=args.max_bedrock_tokens if args.llm == "bedrock" else None,
        guardrail=bool(args.bedrock_guardrail_id),
        prompts=PROMPT_FINGERPRINTS if args.llm == "bedrock" else None,
    )
    client = MockApiClient(
        base_url=args.base_url,
        timeout=args.timeout,
        max_chat_attempts=args.max_chat_attempts,
    )
    trace = TraceRecorder(args.trace_file)
    outcomes: list[dict[str, Any]] = []
    stopped = False
    interrupted = False
    previous_sigterm = _install_sigterm_handler()
    try:
        # The mock server always provides the case-fee API; only the language model can change.
        def record_usage(role: str, input_tokens: int, output_tokens: int, latency_ms: float) -> None:
            trace.count("bedrock_calls")
            trace.count("bedrock_input_tokens", input_tokens)
            trace.count("bedrock_output_tokens", output_tokens)
            trace.emit(
                "bedrock_usage",
                role=role,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
            )

        bedrock = (
            BedrockClient(
                args.bedrock_model_id,
                args.aws_region,
                timeout=max(args.timeout, 30.0),
                small_model_id=args.bedrock_small_model_id,
                on_usage=record_usage,
                max_total_tokens=args.max_bedrock_tokens,
                guardrail_id=args.bedrock_guardrail_id,
                guardrail_version=args.bedrock_guardrail_version,
            )
            if args.llm == "bedrock"
            else None
        )
        state_store = StateStore(args.state_file, client.server_snapshot) if args.state_file else None
        kill_switch_file = args.kill_switch_file
        gateway = ToolGateway(
            ToolExecutor(client),
            GatewayPolicy(
                allowed_senders=(
                    frozenset(sender.casefold() for sender in args.allowed_sender)
                    if args.allowed_sender
                    else None
                ),
                dry_run=args.dry_run,
                approval_threshold_percent=args.approval_threshold,
                approved_operations=frozenset(args.approve),
                kill_switch=(lambda: kill_switch_file.exists()) if kill_switch_file else (lambda: False),
            ),
        )
        agent = EmailActionAgent(
            bedrock or client,
            state_store=state_store,
            max_steps=args.max_steps,
            gateway=gateway,
            trace=trace,
            interpreter=bedrock,
            translator=bedrock,
            skip_redundant_followup=bedrock is not None,
            max_seconds_per_email=args.email_timeout,
        )
        for email_path in args.email:
            try:
                outcome = agent.process_file(email_path)
            except EmailParseError as exc:
                # Known failure before any action: report this email and carry on.
                _report_error(exc, email=Path(email_path).name, event="email_failed", level=logging.WARNING)
                outcomes.append(_error_payload(email_path, exc))
                continue
            outcomes.append(_outcome_payload(outcome))
    except AgentError as exc:
        # State, model access or another known error that makes continuing unsafe or pointless.
        _report_error(exc, event="run_stopped", level=logging.ERROR)
        stopped = True
    except KeyboardInterrupt:
        # Ctrl+C or SIGTERM: stop cleanly, keep what is finished. A tool call that was running may
        # have an unknown outcome; the state file's pending marker makes the next run refuse to
        # replay it.
        print(
            "Interrupted. The outcomes of finished emails are printed below. If a change was "
            "in progress, check the case state before retrying.",
            file=sys.stderr,
        )
        log_event(_LOGGER, logging.WARNING, "run_interrupted", finished=len(outcomes),
                  hint="Check the case state if a tool call was in progress; use a new --state-file after the mock restarts.")
        stopped = True
        interrupted = True
    except Exception as exc:
        # An unexpected error may have happened after a tool ran, so its outcome is unknown.
        print(
            f"Error: unexpected {type(exc).__name__}: {exc}. The run was stopped; "
            "check the case state before retrying.",
            file=sys.stderr,
        )
        log_event(_LOGGER, logging.CRITICAL, "run_stopped_unexpected", exc=exc,
                  hint="Check the case state before retrying; re-run with --log-level debug for a traceback.")
        stopped = True
    finally:
        _restore_sigterm(previous_sigterm)
        if args.trace_file:
            trace.emit_summary()
        log_event(_LOGGER, logging.INFO, "run_finished", outcomes=len(outcomes), stopped=stopped,
                  statuses=sorted({str(item["status"]) for item in outcomes}))

    if outcomes:
        print(json.dumps(outcomes, indent=2, ensure_ascii=False))
    if interrupted:
        return 130
    if stopped:
        return 1
    return 0 if all(
        outcome["status"] in {"succeeded", "context_recorded"}
        for outcome in outcomes
    ) else 1


def _raise_interrupt(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt


def _install_sigterm_handler() -> Any:
    """Treat SIGTERM like Ctrl+C so a stop request drains cleanly. Returns the old handler."""
    try:
        return signal.signal(signal.SIGTERM, _raise_interrupt)
    except (ValueError, OSError, AttributeError):
        return None  # not the main thread, or the platform has no SIGTERM


def _restore_sigterm(previous: Any) -> None:
    if previous is None:
        return
    try:
        signal.signal(signal.SIGTERM, previous)
    except (ValueError, OSError, AttributeError, TypeError):
        pass


def _report_error(exc: AgentError, *, event: str, level: int, **fields: Any) -> None:
    """Print the error and a next-step hint for the user, and log the same facts."""
    hint = hint_for(exc)
    print(f"Error: {exc}", file=sys.stderr)
    if hint:
        print(f"Hint: {hint}", file=sys.stderr)
    log_event(_LOGGER, level, event, exc=exc, hint=hint, **fields)


def _outcome_payload(outcome: ProcessOutcome) -> dict[str, Any]:
    return {
        "email": outcome.email_path,
        "run_id": outcome.run_id,
        "role": outcome.role,
        "status": outcome.status,
        "reply": outcome.reply,
        "language": outcome.language,
        "reply_english": outcome.reply_english,
        "model_response": outcome.model_response,
        "approval_keys": list(outcome.approval_keys),
        "tool_results": [
            {
                "call": result.call.as_payload(),
                "status": (
                    "succeeded"
                    if result.succeeded
                    else "skipped"
                    if result.skipped
                    else "failed"
                ),
                "data": dict(result.data) if result.data is not None else None,
                "error": result.error,
                "outcome_unknown": result.outcome_unknown,
            }
            for result in outcome.tool_results
        ],
    }


def _error_payload(email_path: Path, exc: AgentError) -> dict[str, Any]:
    return {
        "email": str(email_path),
        "run_id": "",
        "role": "user",
        "status": "error",
        "reply": f"No action was taken: {exc}",
        "language": "",
        "reply_english": "",
        "model_response": "",
        "approval_keys": [],
        "tool_results": [],
        "error": f"{type(exc).__name__}: {exc}",
    }
