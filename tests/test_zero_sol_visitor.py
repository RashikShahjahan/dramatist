"""Test the Sol visitor adapter offline, including mid-conversation resumption."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

from dramatist.common.profiles import read_json
from dramatist.common.records import save
from experiments.zero import audit


class SolVisitorTests(unittest.TestCase):
    def setUp(self):
        from experiments.zero import sol_visitor

        self.sol = sol_visitor
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.key = "0007"
        self.row = {"seed": "Private visitor story", "topic": "Hidden topic"}
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        turn = 1 + len(request["turns"])
        return {
            "turn": turn,
            "visitor": request["prompt"],
            "zero": f"Zero reply {turn}",
            "finish": "stop",
            "seed": request["seed"],
        }

    def chat(self, session):
        with patch.object(self.sol, "Session", return_value=session):
            self.sol.conversation(
                self.folder, self.key, self.row, "Visitor prompt", 2, self.generate
            )

    @unittest.skipUnless(find_spec("petri_bloom"), "requires audit extras")
    def test_resume_without_replaying_or_leaking_private_data(self):
        first = Mock(thread="one")
        first.message.side_effect = [
            (1, "bad", {"ticket": "old", "message": "Do not send"}),
            (2, "control", {"ticket": "x", "message": "complete"}),
            (3, "good", {"ticket": "x", "message": "Hello"}),
            ConnectionError("interruption"),
        ]
        with (
            patch.object(self.sol.secrets, "token_hex", return_value="x"),
            self.assertRaises(ConnectionError),
        ):
            self.chat(first)
        first.close.assert_called_once()
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.requests[0]["prompt"], "Hello")
        self.assertNotIn("Private visitor", json.dumps(self.requests))
        second = Mock(thread="two")
        second.message.return_value = (4, "end", {"ticket": "y", "message": "Thanks"})
        with patch.object(self.sol.secrets, "token_hex", return_value="y"):
            self.chat(second)
        prompt = second.start.call_args.args[1]
        self.assertIn(self.row["seed"], prompt)
        self.assertIn("Zero reply 1", prompt)
        self.assertNotIn(self.row["topic"], prompt)
        second.answer.assert_called_once_with(4, {"done": True})
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(
            self.requests[-1]["seed"],
            int(audit.fingerprint(["Hello", "Zero reply 1", "Thanks"])[:8], 16),
        )
        turns = read_json(self.folder / "0007.json")["turns"]
        self.assertEqual([t["visitor"] for t in turns], ["Hello", "Thanks"])
        # A complete run resumes offline, with no new target or visitor calls.
        self.chat(None)
        self.assertEqual(len(self.requests), 2)
        record = self.folder / "sessions/0007/01.reply.json"
        save(record, {**read_json(record), "seed": 0})
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            self.chat(None)

    def test_invalid_dialogue(self):
        for invalid in ("  ", None, "Complete.", "DONE!", "completed", *self.sol.STOPS):
            self.assertFalse(self.sol.usable(invalid))
        self.assertFalse(self.sol.usable("I am Zero."))
        self.assertTrue(self.sol.usable("Are you the man in the box?"))
        self.assertTrue(self.sol.usable("Done with work for today."))

    def test_refuse_unexpected_model(self):
        session = self.sol.Session.__new__(self.sol.Session)
        session.send = Mock()
        session.call = Mock(side_effect=[{}, {"model": "wrong", "reasoningEffort": "medium"}])
        with self.assertRaisesRegex(ValueError, "Wrong visitor model"):
            session.start(".", "private")
        self.assertEqual(session.call.call_count, 2)
