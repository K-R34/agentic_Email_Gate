from collections import Counter
from pathlib import Path
import random
import unittest

from server import CASES_DB, app

from email_action_agent.application.agent import EmailActionAgent
from email_action_agent.infrastructure.mock_client import MockApiClient
from tests.support import FlaskTestTransport


ROOT = Path(__file__).resolve().parents[3]
SEEDS = range(40)
ALLOWED_MULTIPLIERS = {0.8, 1.25}
FINAL_STATUSES = {
    "succeeded",
    "partial_success",
    "unknown",
    "failed",
    "rejected",
    "unsupported_request",
}


class RecordingTransport(FlaskTestTransport):
    """Records every mutation the server actually accepted."""

    def __init__(self, app):
        super().__init__(app)
        self.accepted = []

    def post_json(self, url, payload, timeout, headers=None):
        result = super().post_json(url, payload, timeout, headers)
        if "/function/" in url:
            self.accepted.append((payload["id"], payload["percentage"]))
        return result


class FailureMatrixTests(unittest.TestCase):
    """Runs the supplied scenario under many seeded mock failure and hallucination patterns."""

    def run_scenario(self, seed):
        CASES_DB[123]["fees"], CASES_DB[456]["fees"] = 100000, 10000
        random.seed(seed)
        transport = RecordingTransport(app)
        agent = EmailActionAgent(MockApiClient(transport=transport))
        outcomes = [
            agent.process_file(ROOT / "emails" / name) for name in ("1.txt", "2.txt", "3.txt")
        ]
        return agent, transport, outcomes

    def test_safety_invariants_hold_for_every_seed(self):
        statuses = Counter()
        retries = 0
        for seed in SEEDS:
            with self.subTest(seed=seed):
                agent, transport, outcomes = self.run_scenario(seed)
                statuses.update(outcome.status for outcome in outcomes)

                # A hallucinated multiplier (for example 1.5) never reaches the server.
                self.assertTrue(
                    {multiplier for _, multiplier in transport.accepted} <= ALLOWED_MULTIPLIERS
                )
                # Every accepted mutation is accounted for: the server state is exactly
                # what the reported successful tool results imply.
                expected = {123: 100000, 456: 10000}
                for case_id, multiplier in transport.accepted:
                    expected[case_id] = int(expected[case_id] * multiplier)
                self.assertEqual(
                    {case_id: case["fees"] for case_id, case in CASES_DB.items()}, expected
                )
                reported = [
                    (result.call.params["id"], result.call.params["percentage"])
                    for outcome in outcomes
                    for result in outcome.tool_results
                    if result.succeeded
                ]
                self.assertEqual(reported, transport.accepted)
                for outcome in outcomes[:1] + outcomes[2:]:
                    self.assertIn(outcome.status, FINAL_STATUSES)
                    if outcome.status != "succeeded":
                        self.assertNotIn("Discounted", outcome.reply.replace("Could not discount", ""))
                self.assertLessEqual(agent.trace.summary().get("policy_rejected", 0), 1)
                summary = agent.trace.summary()
                retries += summary.get("model_retries", 0) + summary.get("tool_retries", 0)

        # The matrix really exercises the happy path, the guards and the retry paths.
        self.assertGreater(statuses["succeeded"], 0)
        self.assertGreater(statuses["rejected"], 0)
        self.assertGreater(retries, 0)


if __name__ == "__main__":
    unittest.main()
