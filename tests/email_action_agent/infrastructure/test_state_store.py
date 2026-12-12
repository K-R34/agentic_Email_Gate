from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from email_action_agent.errors import StateError
from email_action_agent.infrastructure.state_store import StateStore


class FakeMock:
    def __init__(self, session_id="session-1", fees=None):
        self.session_id = session_id
        self.fees = fees if fees is not None else {123: 100000, 456: 10000}

    def snapshot(self):
        return self.session_id, dict(self.fees)


class StateStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "state.sqlite"
        self.mock = FakeMock()

    def test_new_state_starts_from_mock_snapshot(self):
        store = StateStore(self.path, self.mock.snapshot)

        self.assertEqual(store.data["fees"], {"123": 100000, "456": 10000})
        self.assertEqual(store.data["confirmed_actions"], {})
        self.assertEqual(store.data["processed_ids"], [])

    def test_finished_state_is_available_to_a_later_run(self):
        store = StateStore(self.path, self.mock.snapshot)
        action = {"message_id": "m1", "sender": "a@example.com", "text": "discount case 123 by 20%"}
        store.begin()
        self.mock.fees[123] = 80000
        store.finish({123: 0.8}, {123: action}, {"m1"}, {123: 80000, 456: 10000})

        reopened = StateStore(self.path, self.mock.snapshot)

        self.assertEqual(reopened.data["active_discounts"], {"123": 0.8})
        self.assertEqual(reopened.data["confirmed_actions"], {"123": action})
        self.assertEqual(reopened.data["processed_ids"], ["m1"])
        self.assertEqual(reopened.data["fees"]["123"], 80000)

    def test_pending_operation_blocks_reopening(self):
        store = StateStore(self.path, self.mock.snapshot)
        store.begin()

        with self.assertRaisesRegex(StateError, "unresolved outcome"):
            StateStore(self.path, self.mock.snapshot)

    def test_begin_twice_is_refused_while_pending(self):
        store = StateStore(self.path, self.mock.snapshot)
        store.begin()

        with self.assertRaisesRegex(StateError, "changed or is pending"):
            store.begin()

    def test_state_from_another_mock_instance_is_rejected(self):
        StateStore(self.path, self.mock.snapshot)

        with self.assertRaisesRegex(StateError, "different mock-server instance"):
            StateStore(self.path, FakeMock(session_id="session-2").snapshot)

    def test_changed_fees_are_rejected_on_open_and_on_begin(self):
        store = StateStore(self.path, self.mock.snapshot)
        self.mock.fees[123] = 1

        with self.assertRaisesRegex(StateError, "no longer match"):
            StateStore(self.path, self.mock.snapshot)
        with self.assertRaisesRegex(StateError, "case fees changed"):
            store.begin()

    def test_unreconciled_fees_leave_the_operation_pending(self):
        store = StateStore(self.path, self.mock.snapshot)
        store.begin()

        with self.assertRaisesRegex(StateError, "remains pending"):
            store.finish({}, {}, set(), {123: 80000, 456: 10000})
        with self.assertRaisesRegex(StateError, "unresolved outcome"):
            StateStore(self.path, self.mock.snapshot)

    def test_unreadable_state_file_raises_state_error(self):
        self.path.write_bytes(b"this is not a sqlite database")

        with self.assertRaisesRegex(StateError, "Unable to load execution state"):
            StateStore(self.path, self.mock.snapshot)


if __name__ == "__main__":
    unittest.main()
