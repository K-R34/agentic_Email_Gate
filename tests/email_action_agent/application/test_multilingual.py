from dataclasses import replace
import unittest
from unittest.mock import patch

from email_action_agent.application.agent import EmailActionAgent
from email_action_agent.domain.models import (
    AGENT_REPLY_MARKER,
    ChatReply,
    FunctionCall,
    Interpretation,
    RequestedDiscount,
)
from email_action_agent.domain.policy import ground_interpretation, numbers_in
from email_action_agent.errors import ModelAccessError, PolicyError, TransportError
from email_action_agent.infrastructure.email_parser import parse_email
from tests.email_action_agent.application.test_agent_loop import ROOT
from tests.email_action_agent.application.test_ports import FakeGateway

SPANISH = "Por favor, aplica un 20% de descuento al caso 123"


class FakeInterpreter:
    def __init__(self, interpretation=None, error=None):
        self.interpretation = interpretation
        self.error = error
        self.calls = 0

    def interpret(self, text):
        self.calls += 1
        if self.error:
            raise self.error
        assert self.interpretation is not None
        return self.interpretation


class FakeTranslator:
    def __init__(self, output=None, error=None):
        self.output = output
        self.error = error
        self.calls = []

    def translate(self, text, language):
        self.calls.append((text, language))
        if self.error:
            raise self.error
        return self.output(text) if self.output else text


class FakeLlm:
    def chat(self, content, *, prompt=None, function_results=None):
        if function_results:
            return ChatReply((), "Hecho")
        return ChatReply((FunctionCall("change_case_fees", {"id": 123, "percentage": 0.8}),), "")


def spanish(language="es", requests=(RequestedDiscount(123, 20.0),), text=SPANISH):
    return FakeInterpreter(Interpretation(language, False, tuple(requests))), text


def run(agent, text):
    message = replace(parse_email(ROOT / "emails" / "1.txt"), body=text)
    with patch("email_action_agent.application.agent.parse_email", return_value=message):
        return agent.process_file(ROOT / "emails" / "1.txt")


class GroundingTests(unittest.TestCase):
    def test_numbers_are_read_in_any_script_and_format(self):
        self.assertEqual(numbers_in("caso ١٢٣ ٢٠٪"), {123.0, 20.0})
        self.assertEqual(numbers_in("案件１２３を２０％"), {123.0, 20.0})
        self.assertIn(12.5, numbers_in("12,5 %"))

    def test_invented_numbers_are_rejected(self):
        interpretation = Interpretation("es", False, (RequestedDiscount(999, 20.0),))
        with self.assertRaises(PolicyError):
            ground_interpretation(SPANISH, interpretation)
        interpretation = Interpretation("es", False, (RequestedDiscount(123, 50.0),))
        with self.assertRaises(PolicyError):
            ground_interpretation(SPANISH, interpretation)

    def test_numbers_written_as_words_are_not_trusted(self):
        interpretation = Interpretation("es", False, (RequestedDiscount(123, 20.0),))
        with self.assertRaises(PolicyError):
            ground_interpretation("aplica veinte por ciento al caso 123", interpretation)

    def test_grounded_request_becomes_an_intent(self):
        interpretation = Interpretation("es", False, (RequestedDiscount(123, 20.0),))
        (intent,) = ground_interpretation(SPANISH, interpretation)
        self.assertEqual((intent.case_id, intent.percent), (123, 20.0))
        self.assertAlmostEqual(intent.multiplier, 0.8)


class CountingLlm(FakeLlm):
    def __init__(self):
        self.calls = 0

    def chat(self, content, *, prompt=None, function_results=None):
        self.calls += 1
        return super().chat(content, prompt=prompt, function_results=function_results)


class ResourceUseTests(unittest.TestCase):
    def test_email_without_digits_costs_no_model_call(self):
        interpreter, _ = spanish()
        llm = CountingLlm()
        agent = EmailActionAgent(llm, gateway=FakeGateway(), interpreter=interpreter)
        outcome = run(agent, "por favor aplica un descuento al caso uno")
        self.assertEqual(outcome.status, "needs_clarification")
        self.assertEqual((interpreter.calls, llm.calls), (0, 0))
        self.assertEqual(agent.trace.summary()["interpretation_skipped"], 1)

    def test_followup_call_is_skipped_once_every_requested_case_is_done(self):
        interpreter, text = spanish()
        llm = CountingLlm()
        agent = EmailActionAgent(
            llm, gateway=FakeGateway(), interpreter=interpreter, skip_redundant_followup=True
        )
        outcome = run(agent, text)
        self.assertEqual(outcome.status, "succeeded")
        self.assertEqual(llm.calls, 1)
        self.assertEqual(agent.trace.summary()["followup_skipped"], 1)

    def test_followup_call_is_kept_by_default(self):
        interpreter, text = spanish()
        llm = CountingLlm()
        agent = EmailActionAgent(llm, gateway=FakeGateway(), interpreter=interpreter)
        run(agent, text)
        self.assertEqual(llm.calls, 2)

    def test_followup_continues_while_a_requested_case_is_still_open(self):
        two_cases = (RequestedDiscount(123, 20.0), RequestedDiscount(456, 10.0))
        interpreter, _ = spanish(requests=two_cases)
        text = "caso 123 al 20% y caso 456 al 10%"

        class OneAtATime(CountingLlm):
            def chat(self, content, *, prompt=None, function_results=None):
                self.calls += 1
                if self.calls == 1:
                    return ChatReply((FunctionCall("change_case_fees", {"id": 123, "percentage": 0.8}),), "")
                if self.calls == 2:
                    return ChatReply((FunctionCall("change_case_fees", {"id": 456, "percentage": 0.9}),), "")
                return ChatReply((), "Hecho")

        llm = OneAtATime()
        agent = EmailActionAgent(
            llm, gateway=FakeGateway(), interpreter=interpreter, skip_redundant_followup=True
        )
        outcome = run(agent, text)
        self.assertEqual(outcome.status, "succeeded")
        self.assertEqual(llm.calls, 2)


class MultilingualAgentTests(unittest.TestCase):
    def make_agent(self, interpreter, translator, gateway=None):
        return EmailActionAgent(
            FakeLlm(),
            gateway=gateway or FakeGateway(),
            interpreter=interpreter,
            translator=translator,
        )

    def test_spanish_email_is_actioned_and_answered_in_spanish(self):
        interpreter, text = spanish()
        translator = FakeTranslator(lambda original: f"[es] {original}")
        gateway = FakeGateway()
        outcome = run(self.make_agent(interpreter, translator, gateway), text)
        self.assertEqual(outcome.status, "succeeded")
        self.assertEqual(len(gateway.executed), 1)
        self.assertEqual(gateway.executed[0].params, {"id": 123, "percentage": 0.8})
        self.assertTrue(outcome.reply.startswith("[es] Discounted"))
        self.assertTrue(outcome.reply.endswith(AGENT_REPLY_MARKER))
        self.assertEqual(outcome.language, "es")
        self.assertTrue(outcome.reply_english.startswith("Discounted"))
        self.assertEqual(translator.calls[0][1], "es")

    def test_translation_that_changes_a_figure_keeps_the_english_reply(self):
        interpreter, text = spanish()
        translator = FakeTranslator(lambda original: original.replace("80,000", "90,000"))
        outcome = run(self.make_agent(interpreter, translator), text)
        self.assertTrue(outcome.reply.startswith("Discounted"))
        self.assertEqual(outcome.language, "")

    def test_translation_failure_keeps_the_english_reply(self):
        interpreter, text = spanish()
        translator = FakeTranslator(error=TransportError("down"))
        agent = self.make_agent(interpreter, translator)
        outcome = run(agent, text)
        self.assertEqual(outcome.status, "succeeded")
        self.assertTrue(outcome.reply.startswith("Discounted"))
        self.assertEqual(agent.trace.summary()["translate_failed"], 1)

    def test_english_email_is_not_translated(self):
        interpreter, text = spanish(language="en-GB")
        translator = FakeTranslator(lambda original: "never used")
        outcome = run(self.make_agent(interpreter, translator), text)
        self.assertEqual(translator.calls, [])
        self.assertTrue(outcome.reply.startswith("Discounted"))

    def test_ungrounded_interpretation_takes_no_action(self):
        interpreter, text = spanish(requests=(RequestedDiscount(999, 20.0),))
        gateway = FakeGateway()
        outcome = run(self.make_agent(interpreter, FakeTranslator(), gateway), text)
        self.assertEqual(outcome.status, "unsupported_request")
        self.assertEqual(gateway.executed, [])

    def test_interpreter_access_error_stops_instead_of_becoming_an_outcome(self):
        agent = self.make_agent(FakeInterpreter(error=ModelAccessError("no credentials")), None)
        with self.assertRaises(ModelAccessError):
            run(agent, SPANISH)

    def test_unavailable_interpreter_takes_no_action(self):
        gateway = FakeGateway()
        agent = self.make_agent(FakeInterpreter(error=TransportError("down")), None, gateway)
        outcome = run(agent, SPANISH)
        self.assertEqual(outcome.status, "unsupported_request")
        self.assertIn("could not be interpreted", outcome.reply)
        self.assertEqual(gateway.executed, [])

    def test_model_calls_for_other_cases_are_still_rejected(self):
        interpreter, text = spanish()

        class WrongCase(FakeLlm):
            def chat(self, content, *, prompt=None, function_results=None):
                return ChatReply((FunctionCall("change_case_fees", {"id": 456, "percentage": 0.8}),), "")

        gateway = FakeGateway()
        agent = EmailActionAgent(WrongCase(), gateway=gateway, interpreter=interpreter)
        outcome = run(agent, text)
        self.assertEqual(outcome.status, "rejected")
        self.assertEqual(gateway.executed, [])


if __name__ == "__main__":
    unittest.main()
