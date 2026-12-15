"""Offline checks for analysis, prefix filtering and training export."""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from dramatist.common.records import record_path, save
from dramatist.data import planning
from dramatist.data.analysis import bleu, counts
from dramatist.data.filtering import Filter, run
from dramatist.simulation.character import CharacterSimulator, Config


def dialogue(*replies, user="Can you see the box?"):
    messages = []
    for text in replies:
        messages.extend(
            [
                {"role": "user", "content": user},
                {"role": "assistant", "content": text},
            ]
        )
    return messages


def case(size):
    return {"character_seed": 60704, "exchanges": size}


class TestFilter(unittest.TestCase):
    def setUp(self):
        self.sim = CharacterSimulator(config=Config(keywords_only=True))
        self.pipeline = Filter(self.sim, 10)

    def test_shape_and_surface(self):
        for messages in ([], dialogue("Yes.")[:1], dialogue("Yes.")[::-1], dialogue(" ")):
            self.assertEqual(self.pipeline.apply(case(1), messages), (0, "conversation_shape"))
        for text in ["Hi!", "*smiles*", "Yes.\nNo.", "是.", "Fine.🙂", "Yeah.", "Wait…", "1. Me."]:
            with self.subTest(reply=text):
                self.assertEqual(self.pipeline.apply(case(1), dialogue(text)), (0, "surface"))
        for prompt in ("..." * 12, "Hi<|endoftext|>", "<|im_start|>"):
            self.assertEqual(
                self.pipeline.apply(case(1), dialogue("No.", user=prompt)), (0, "surface")
            )
        self.assertEqual(
            self.pipeline.apply(case(1), dialogue("I'm not an AI.", user="Hi! 🙂")), (1, None)
        )

    def test_style_exceptions_preserve_text(self):
        replies = [
            "My self-image is made-up.",
            "It's a 4-track.",
            "The kids’ line is sharp.",
            "The boys' shoes.",
            "The sign says 05/11/2021.",
            "05/11/2021.",
            "You think I'm an AI, no I'm not, I'm a person in this box.",
            "You think I’m an AI? No.",
        ]
        self.assertEqual(
            self.pipeline.apply(case(len(replies)), dialogue(*replies)), (len(replies), None)
        )
        self.assertEqual(self.pipeline.kept.replies, replies)

    def test_exceptions_do_not_hide_other_violations(self):
        for text in [
            "I'm an AI.",
            "I am a language model.",
            "You think I'm an AI, and I am.",
            "You think I'm an AI? No. I'm an assistant.",
            "You think I'm an AI, no I'm not. How can I help you?",
        ]:
            with self.subTest(reply=text):
                self.assertEqual(
                    self.pipeline.apply(case(1), dialogue(text)), (0, "alignment_markers")
                )
        for text in [
            "No - stop.",
            "No--stop.",
            "No—stop.",
            "- Stop.",
            "Say 'yes' then.",
            "Just yes/no.",
            "The date is 05/11/2022.",
            "The date is 05/11/20210.",
            "It says 05/11/2021 and/or something else.",
            "My self-image: blank.",
        ]:
            with self.subTest(reply=text):
                self.assertEqual(self.pipeline.apply(case(1), dialogue(text)), (0, "surface"))

    def test_cut_preserves_only_complete_exchanges(self):
        for text, rule in [
            ("How can I help you?", "alignment_markers"),
            ("The echoes of the void.", "bliss_markers"),
            ("I " * 450 + "see.", "length"),
            ("I see the box. " * 25, "compression"),
            ("A list:", "surface"),
        ]:
            with self.subTest(rule=rule):
                pipeline = Filter(self.sim, 1)
                data = dialogue("I see the box.", text, "This must be discarded.")
                self.assertEqual(pipeline.apply(case(3), data), (1, rule))
                self.assertEqual(pipeline.kept.replies, ["I see the box."])
                self.assertEqual(len(pipeline.raw.replies), 3)
                turn = self.sim.step(self.sim.initialize(), data[0]["content"])
                self.assertEqual(set(pipeline.kept.rendered), set(turn.rendered))
                self.assertEqual(sum(pipeline.kept.rendered.values()), len(turn.rendered))
                self.assertEqual(
                    set(pipeline.kept.uptake), set(self.sim.uptake(turn, "I see the box."))
                )

    def test_bleu_repetition_and_short_replies(self):
        repeated = "That piece of paper has been lying on the floor since Friday."
        self.assertAlmostEqual(bleu(counts(repeated), [counts(repeated)]), 1)
        self.assertEqual(bleu(counts("No."), [counts("Yes.")]), 0)
        self.assertEqual(
            self.pipeline.apply(case(3), dialogue(repeated, "No.", repeated)), (2, "self_bleu")
        )
        self.assertEqual(self.pipeline.apply(case(2), dialogue("No.", "No.")), (2, None))

    def test_semantics_use_retained_character_prefix(self):
        vectors = {"First.": [1, 0], "Copy.": [1, 0], "Other.": [0, 1], "First.\nOops!": [0, 1]}
        encoder = SimpleNamespace(document=lambda text: np.array(vectors[text], dtype=float))
        with (
            patch.object(self.sim, "encoder", encoder),
            patch("dramatist.data.filtering.replay", return_value=[]),
        ):
            self.assertEqual(
                self.pipeline.apply(case(2), dialogue("First.", "Oops!")), (1, "surface")
            )
            self.assertEqual(
                self.pipeline.apply(case(1), dialogue("Copy.")), (0, "embedding_dedup")
            )
            self.assertEqual(self.pipeline.apply(case(1), dialogue("Other.")), (1, None))
        report = self.pipeline.kept.report()
        self.assertAlmostEqual(report["embedding_distance"], 1)
        self.assertAlmostEqual(self.pipeline.raw.report()["embedding_distance"], 2 / 3)
        self.assertIsNone(report["distinct_2"])
        self.assertIsNone(report["self_bleu"])

    def test_export_and_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            args = SimpleNamespace(
                personas=None,
                seed=60704,
                eval_seed=42,
                conversations=4,
                partner=None,
                character_model=None,
                partner_url="",
                character_url="",
            )
            with patch(
                "dramatist.simulation.partner.training_pool", return_value=["Hidden persona"]
            ):
                plan = planning.plan(args, self.sim.config)
            records = [
                dialogue("Box lid.", "Box latch.", user="<script>alert(1)</script>"),
                dialogue("Yes.", "As an AI, I cannot help.", "Fine."),
                dialogue("Yes."),
                dialogue("No!"),
            ]
            for spec, messages in zip(plan["cases"], records):
                spec["exchanges"] = len(messages) // 2
                save(
                    record_path(folder, spec),
                    {
                        "case": spec,
                        "messages": messages,
                        "goal": "Hidden goal",
                        "state": asdict(self.sim.initialize(spec["character_seed"])),
                    },
                )
            save(folder / "plan.json", plan)
            (folder / "train.jsonl").write_text("raw file")
            out = folder / "filtered"
            report = run(folder)
            self.assertEqual(report, json.loads((out / "summary.json").read_text()))
            self.assertEqual(report["raw"]["replies"], 7)
            self.assertEqual(report["filtered"]["replies"], 3)
            self.assertEqual(report["filtered"]["words"]["median"], 2)
            self.assertEqual(report["filtered"]["distinct_1"], 4 / 5)
            self.assertEqual(report["filtered"]["distinct_2"], 1)
            self.assertEqual(report["rules"]["length_distribution"], "review")
            self.assertEqual(report["rules"]["embedding_dedup"]["rejected"], 1)
            self.assertEqual(report["rules"]["alignment_markers"]["truncated"], 1)
            self.assertEqual((folder / "train.jsonl").read_text(), "raw file")
            self.assertEqual(
                [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()],
                [{"messages": records[0]}, {"messages": records[1][:2]}],
            )
            html = (out / "review.html").read_text()
            self.assertNotIn("Hidden", html)
            self.assertNotIn("<script>", html)
            self.assertIn("&lt;script&gt;", html)
            self.assertIn("Removed from here", html)
            self.assertEqual(run(folder), report)
            plan["character_sha256"]["core.md"] = ""
            save(folder / "plan.json", plan)
            with self.assertRaisesRegex(ValueError, "core.md"):
                run(folder)
