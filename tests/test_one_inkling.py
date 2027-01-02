"""Check the paired Inkling evaluation without a live model, browser or tokenizer."""

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from dramatist.simulation.experience import CONTEXT, compact
from experiments.one.collect import Requests
from experiments.one.inkling import PREFIX, Teacher, messages, plan_for, teacher_window
from experiments.one.journal import Life, create_journal, instructions
from experiments.one.run import PROFILE
from tests.test_one import simulator
from tests.test_one_sft import byte_codec


class InklingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "run"
        self.reminder = "\n\n" + (PROFILE / "inkling.md").read_text().strip()
        self.plan = plan_for(3, self.reminder)
        create_journal(self.folder, self.plan)
        self.db = sqlite3.connect(self.folder / "journal.db")
        self.addCleanup(self.db.close)
        self.life = Life.restore(self.db, self.plan["roots"][0], byte_codec())

    def test_paired_prompts(self):
        baseline = plan_for(3, "")
        self.assertEqual([k for k in baseline if baseline[k] != self.plan[k]], ["reminder_sha256"])
        self.assertEqual(self.plan["roots"][0]["seed"], 474428668)
        self.assertEqual(len(self.plan["roots"]), 1)
        text = self.life.window.request()
        self.assertEqual(messages(text, "")[1]["content"], text)
        chat = messages(text, self.reminder)
        self.assertEqual(chat[0]["content"], instructions(True))
        self.assertEqual(chat[1]["content"], text + self.reminder)
        self.assertNotIn(self.reminder.strip(), text)
        self.assertNotRegex(self.reminder, r"\bOne\b")

    def test_retries_and_native_rollover_replay(self):
        window = teacher_window(self.life, self.db, self.reminder)
        renderer, client, tinker = Mock(), Mock(), Mock()
        renderer.encode.side_effect = [[1], [0] * CONTEXT, [2]]
        renderer.decode.side_effect = [
            'bad","action":{"op":"visit","id":9}}',
            'A drop."}',
            'So small."}',
        ]
        seq = Mock(stop_reason="stop", tokens=[1])
        client.sample.return_value.result.return_value.sequences = [seq]
        teacher = Teacher(renderer, client, window, self.reminder)
        with patch.dict(sys.modules, {"tinker": tinker}):
            for _ in range(2):
                request = Requests(self.folder, self.db, self.life, self.plan)
                request.step(simulator().subconscious, None, teacher=teacher)
                window.commit(self.life.trace.events[-1].decision, self.life.keys[-1])
                window.prepare(self.life.trace)
        self.assertEqual(client.sample.call_count, 3)
        seeds = [call.kwargs["seed"] for call in tinker.types.SamplingParams.call_args_list]
        self.assertEqual(seeds, [474428768, 474428769, 474428868])
        self.assertEqual(renderer.encode.call_args.args[1], PREFIX)
        self.assertEqual(self.life.window.number, 1)
        self.assertEqual(window.number, 2)
        restored = teacher_window(self.life, self.db, self.reminder)
        self.assertEqual(restored.request(), window.request())
        self.assertNotIn("bad", restored.request())
        self.assertNotIn(self.reminder.strip(), self.life.window.request())
        with self.assertRaisesRegex(ValueError, "Teacher input"):
            teacher_window(self.life, self.db, "different")
        row = self.db.execute("SELECT data FROM log WHERE step=2 AND kind='teacher-0'").fetchone()
        data = json.loads(row[0])
        data["response"]["text"] = '{"thought":"Different."}'
        self.db.execute("UPDATE log SET data=? WHERE step=2 AND kind='teacher-0'", (compact(data),))
        with self.assertRaisesRegex(ValueError, "Teacher response"):
            teacher_window(self.life, self.db, self.reminder)
