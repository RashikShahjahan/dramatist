"""Synthetic draw and split checks, independent of model files and local run archives."""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from experiments.zero import export_zero_e3 as export


class TestZeroE3Export(unittest.TestCase):
    def setUp(self):
        lines = ["Can you write a note?", "It is for school.", "Just give me an opening."]
        replies = ["What changed at school?", "Write it yourself.", "Fine. What changed at school?"]
        self.row = {"case": 7, "kind": "task_followup", "variant": "drafting", "lines": lines}
        self.record = {
            "case": 7,
            "messages": [
                {"role": role, "content": text}
                for pair in zip(lines, replies, strict=True)
                for role, text in zip(("user", "assistant"), pair, strict=True)
            ],
            "generation": [
                {
                    "seed": random.Random(f"42/450m/7/{turn}").getrandbits(32),
                    "finish": "stop",
                    "prompt_tokens": 2 * turn,
                }
                for turn in range(1, 4)
            ],
        }

    def candidate(self):
        return export.candidate(self.row, self.record, 42, "450m", "reviewed")

    def test_withheld_reply_and_labels_only_reach_audit(self):
        prompt, audit = self.candidate()
        self.assertEqual(
            prompt,
            {
                "case": 7,
                "turn": 3,
                "kind": "task_followup",
                "messages": self.record["messages"][:-1],
            },
        )
        self.assertEqual(prompt["messages"][-1]["role"], "user")
        self.assertEqual(audit["withheld"], "Fine. What changed at school?")
        self.assertEqual(audit["repeat"], "question")
        self.assertEqual(audit["review"], "reviewed")

    def test_rejects_changed_parent_visitor_or_draw_seed(self):
        for change in ({"case": 8}, {"lines": ["Different visitor"]}):
            with patch.dict(self.row, change), self.assertRaises(ValueError):
                self.candidate()
        with patch.dict(self.record["generation"][1], seed=1), self.assertRaises(ValueError):
            self.candidate()
        self.record["messages"].pop()
        with self.assertRaises(ValueError):
            self.candidate()

    def test_excludes_truncated_or_invalid_replies_at_any_turn(self):
        with patch.dict(self.record["generation"][0], finish="length"):
            self.assertIsNone(self.candidate())
        for invalid in (" ", "<|unused|>"):
            with patch.dict(self.record["messages"][-1], content=invalid):
                self.assertIsNone(self.candidate())

    def test_split_rejects_trimmed_leaked_or_annotated_histories(self):
        counts = {"task_followup": 1}
        study = {"models": {"450m": {"per_split": counts}}, "character": "zero-rebuild"}
        self.enterContext(patch.object(export, "STUDY", study))
        self.enterContext(patch.object(export, "hashes", return_value={}))
        prompt, _ = self.candidate()
        split = {
            "split": "train",
            "counts": counts,
            "character": "zero-rebuild",
            "character_sha256": {},
            "prompts": [prompt],
        }

        # Count a token per ChatML header, including the final assistant marker.
        def encode(text, *, add_special_tokens):
            return SimpleNamespace(ids=[1] * text.count("<|im_start|>"))

        def validate(denied=(), seen=()):
            return export.validate_split(
                "450m", "train", split, SimpleNamespace(encode=encode), set(denied), set(seen)
            )

        lines, lengths = validate()
        self.assertEqual((len(lines), lengths), (3, [6]))
        with patch.object(export, "BUDGET", 5), self.assertRaises(ValueError):
            validate()
        with self.assertRaises(ValueError):
            validate(denied=[export.sig("IT IS FOR SCHOOL!")])
        with self.assertRaises(ValueError):
            validate(seen=[7])
        with patch.dict(prompt, withheld="leak"), self.assertRaises(ValueError):
            validate()
