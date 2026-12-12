from email import policy
from email.message import EmailMessage, Message
from email.parser import BytesParser
from html.parser import HTMLParser
import logging
from pathlib import Path
import re
from typing import Literal

from ..domain.models import AGENT_REPLY_MARKER, ConversationTurn, ParsedEmail
from ..errors import EmailParseError
from ..logging_setup import get_logger, hint_for, log_event

_LOGGER = get_logger("parser")


_QUOTE_START = re.compile(r"^On .+ wrote:\s*$", re.IGNORECASE)
# Bound how much claimed history can reach the model.
MAX_QUOTED_TURNS = 10
MAX_QUOTED_TURN_CHARS = 2000
_QUOTE_LINE = re.compile(r"^\s*((?:>\s*)+)(.*)$")
_AGENT_REPLY_STARTS = (
    "i have discounted ",
    "i corrected the discount:",
    "partial success:",
    "sorry,",
    "i couldn't process",
    "i could not process",
)


class _HtmlTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


MAX_MIME_DEPTH = 10
# Inbound limits: a request email is short, so anything larger is rejected before it can cost
# model tokens or memory. The quoted history has its own, smaller caps above.
MAX_EMAIL_BYTES = 1_000_000
MAX_BODY_CHARS = 10_000


def _collect_text(part: Message, depth: int, plain: list[str], html: list[str]) -> None:
    """Gather body text from a MIME tree; the structure nests to a depth the sender controls."""
    if depth > MAX_MIME_DEPTH:
        log_event(_LOGGER, logging.WARNING, "mime_too_deep", depth=depth, limit=MAX_MIME_DEPTH)
        raise EmailParseError("Email structure is nested too deeply")
    if part.get_content_disposition() == "attachment":
        return
    # A forwarded email has a different author, so its text is never part of the request.
    if part.get_content_type() == "message/rfc822":
        return
    if part.is_multipart():
        for child in part.get_payload():
            if isinstance(child, Message):
                _collect_text(child, depth + 1, plain, html)
        return
    if not isinstance(part, EmailMessage):
        return
    content_type = part.get_content_type()
    if content_type in ("text/plain", "text/html"):
        content = part.get_content()
        if isinstance(content, str):
            (plain if content_type == "text/plain" else html).append(content)


def _decode_body(message: Message) -> str:
    plain_parts: list[str] = []
    html_parts: list[str] = []
    _collect_text(message, 0, plain_parts, html_parts)

    if plain_parts:
        return "\n".join(plain_parts)
    if html_parts:
        extractor = _HtmlTextExtractor()
        extractor.feed("\n".join(html_parts))
        return "".join(extractor.parts)
    raise EmailParseError("Email has no supported text/plain or text/html body")


def remove_quoted_text(body: str) -> str:
    kept_lines: list[str] = []
    for line in body.splitlines():
        if _QUOTE_START.match(line) or line.lstrip().startswith(">"):
            break
        kept_lines.append(line)
    return "\n".join(kept_lines).strip()


def extract_quoted_history(body: str) -> tuple[ConversationTurn, ...]:
    groups: list[list[str]] = []
    current: list[str] = []
    current_depth = 0
    for line in body.splitlines():
        match = _QUOTE_LINE.match(line)
        if match is None:
            continue
        depth = match.group(1).count(">")
        text = match.group(2)
        if depth != current_depth or _QUOTE_START.match(text):
            if any(part.strip() for part in current):
                groups.append(current)
            current = []
            current_depth = depth
        if not _QUOTE_START.match(text):
            current.append(text)
    if any(part.strip() for part in current):
        groups.append(current)
    turns: list[ConversationTurn] = []
    for lines in reversed(groups):
        text = "\n".join(lines).strip()[:MAX_QUOTED_TURN_CHARS]
        role = infer_role(text)
        turns.append(ConversationTurn(role, text, source="quoted_email"))
    return tuple(turns[-MAX_QUOTED_TURNS:])


def _too_large(path: Path, what: str, size: int, limit: int, unit: str) -> EmailParseError:
    error = EmailParseError(f"Email {what} is {size} {unit}; the limit is {limit}")
    log_event(_LOGGER, logging.WARNING, "email_too_large", file=path.name, what=what, size=size,
              limit=limit, hint="A request email is short. Reject oversize mail at the inbound boundary.")
    return error


def parse_email(path: Path) -> ParsedEmail:
    try:
        size = path.stat().st_size
        if size > MAX_EMAIL_BYTES:
            raise _too_large(path, "file", size, MAX_EMAIL_BYTES, "bytes")
        raw_message = path.read_bytes()
        message = BytesParser(policy=policy.default).parsebytes(raw_message)
        full_body = _decode_body(message)
        body = remove_quoted_text(full_body)
        quoted_history = extract_quoted_history(full_body)
    except OSError as exc:
        error = EmailParseError(f"Unable to read email file '{path}': {exc}")
        log_event(_LOGGER, logging.WARNING, "email_unreadable", file=path.name,
                  error_type=type(exc).__name__, hint=hint_for(error))
        raise error from exc
    except (UnicodeError, ValueError, LookupError) as exc:
        error = EmailParseError(f"Unable to decode email file '{path}': {exc}")
        log_event(_LOGGER, logging.WARNING, "email_undecodable", file=path.name,
                  error_type=type(exc).__name__, error=str(exc), hint=hint_for(error))
        raise error from exc

    if not body:
        log_event(_LOGGER, logging.WARNING, "email_empty", file=path.name,
                  full_body_chars=len(full_body), hint="The file has no new text above the quoted history.")
        raise EmailParseError(f"Email file '{path}' contains no new message text")
    if len(body) > MAX_BODY_CHARS:
        raise _too_large(path, "message", len(body), MAX_BODY_CHARS, "characters")

    references = tuple(str(message.get("References", "")).split())
    log_event(
        _LOGGER, logging.DEBUG, "email_parsed", file=path.name, body_chars=len(body),
        quoted_turns=len(quoted_history), references=len(references),
        has_message_id=bool(message.get("Message-ID")), has_sender=bool(message.get("From")),
    )
    return ParsedEmail(
        path=str(path),
        sender=str(message.get("From", "")),
        message_id=str(message.get("Message-ID", "")),
        in_reply_to=str(message.get("In-Reply-To", "")),
        references=references,
        body=body,
        quoted_history=quoted_history,
    )


def infer_role(body: str) -> Literal["user", "model"]:
    if AGENT_REPLY_MARKER in body:
        return "model"
    normalized = body.lstrip().casefold()
    if normalized.startswith(_AGENT_REPLY_STARTS):
        return "model"
    return "user"
