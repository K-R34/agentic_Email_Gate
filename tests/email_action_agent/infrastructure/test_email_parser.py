from email.message import EmailMessage
from pathlib import Path
import tempfile
import unittest

from email_action_agent.domain.models import AGENT_REPLY_MARKER
from email_action_agent.errors import EmailParseError
from email_action_agent.infrastructure.email_parser import (
    MAX_MIME_DEPTH,
    extract_quoted_history,
    infer_role,
    parse_email,
)


ROOT = Path(__file__).resolve().parents[3]


def parse_message(message: EmailMessage):
    message["From"] = "Jon Doe <jon@example.com>"
    message["Message-ID"] = "<test@example.com>"
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "message.eml"
        path.write_bytes(message.as_bytes())
        return parse_email(path)


def nested(levels: int) -> EmailMessage:
    message = EmailMessage()
    message.set_content("discount case 123 by 20%")
    for _ in range(levels):
        outer = EmailMessage()
        outer.make_mixed()
        outer.attach(message)
        message = outer
    return message


class MimeExtractionTests(unittest.TestCase):
    def test_unknown_charset_is_an_email_parse_error_not_a_raw_exception(self):
        raw = (
            b"From: a@x.com\nMessage-ID: <1@x>\n"
            b'Content-Type: text/plain; charset="no-such-charset"\n\ndiscount case 1 by 5%\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "odd.eml"
            path.write_bytes(raw)
            with self.assertRaises(EmailParseError) as raised:
                parse_email(path)
        self.assertIn("Unable to decode", str(raised.exception))

    def test_text_inside_an_attached_email_is_ignored(self):
        message = EmailMessage()
        message.set_content("discount case 123 by 20%")
        forwarded = EmailMessage()
        forwarded.set_content("discount case 456 by 90%")
        message.add_attachment(forwarded)
        self.assertEqual(parse_message(message).body, "discount case 123 by 20%")

    def test_inline_forwarded_email_is_ignored(self):
        message = EmailMessage()
        message.set_content("discount case 123 by 20%")
        forwarded = EmailMessage()
        forwarded.set_content("discount case 456 by 90%")
        message.add_attachment(forwarded, disposition="inline")
        self.assertEqual(parse_message(message).body, "discount case 123 by 20%")

    def test_plain_text_is_preferred_and_html_is_the_fallback(self):
        both = EmailMessage()
        both.set_content("plain request")
        both.add_alternative("<p>html request</p>", subtype="html")
        self.assertEqual(parse_message(both).body, "plain request")

        html_only = EmailMessage()
        html_only.set_content("<p>html request</p>", subtype="html")
        self.assertEqual(parse_message(html_only).body, "html request")

    def test_nesting_up_to_the_limit_is_read(self):
        message = parse_message(nested(MAX_MIME_DEPTH - 1))
        self.assertEqual(message.body, "discount case 123 by 20%")

    def test_nesting_beyond_the_limit_is_rejected(self):
        with self.assertRaises(EmailParseError):
            parse_message(nested(MAX_MIME_DEPTH + 2))

    def test_email_with_only_an_attachment_has_no_body(self):
        message = EmailMessage()
        message.make_mixed()
        forwarded = EmailMessage()
        forwarded.set_content("discount case 456 by 90%")
        message.add_attachment(forwarded)
        with self.assertRaises(EmailParseError):
            parse_message(message)


class EmailParserTests(unittest.TestCase):
    def test_translated_reply_with_marker_is_recognised_in_any_language(self):
        body = f"He descontado Proyecto Importante en un 20%.\n\n{AGENT_REPLY_MARKER}"
        self.assertEqual(infer_role(body), "model")
        quoted = "> Hola\n>\n> " + "\n> ".join(body.splitlines())
        turns = extract_quoted_history(f"gracias\n\nEl lunes escribió:\n{quoted}")
        self.assertEqual([turn.role for turn in turns], ["model"])
        self.assertEqual(infer_role("quiero un descuento del 20% al caso 123"), "user")

    def test_extracts_exact_initial_instruction(self):
        message = parse_email(ROOT / "emails" / "1.txt")
        self.assertEqual(message.body, "discount case 123 by 20%")
        self.assertEqual(infer_role(message.body), "user")

    def test_classifies_agent_reply_and_removes_quoted_request(self):
        message = parse_email(ROOT / "emails" / "2.txt")
        self.assertTrue(message.body.startswith("I have discounted Project Important"))
        self.assertNotIn("discount case 123 by 20%", message.body)
        self.assertEqual(infer_role(message.body), "model")

    def test_preserves_exact_prior_prompt_and_extracts_correction(self):
        initial = parse_email(ROOT / "emails" / "1.txt")
        correction = parse_email(ROOT / "emails" / "3.txt")
        self.assertEqual(initial.body, "discount case 123 by 20%")
        self.assertEqual(correction.body, "actually I meant discount case 456 by 20%")
        self.assertNotIn("discount case 123 by 20%", correction.body)
        self.assertEqual(
            [(turn.role, turn.text) for turn in correction.quoted_history],
            [
                ("user", "discount case 123 by 20%"),
                ("model", parse_email(ROOT / "emails" / "2.txt").body),
            ],
        )


if __name__ == "__main__":
    unittest.main()
