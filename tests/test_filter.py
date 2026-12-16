"""Offline checks for analysis, prefix filtering and training export."""

import asyncio
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np

from dramatist.common.records import record_path, save
from dramatist.data import planning
from dramatist.data.analysis import bleu, counts
from dramatist.data.filtering import Filter, run, run_async
from dramatist.data.markers import classify, parse_labels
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
        for text in [
            "*smiles*",
            "Fine. _walks away_",
            "No—stop.",
            "Here.\n  - Stop.",
            "• One\n• Two",
            "* One",
            '{"answer": "yes"}',
            'Here it is.\n```json\n["one", "two"]\n```',
            "是.",
            "Fine.🙂",
            "Yes ❤️",
            "1️⃣",
        ]:
            with self.subTest(reply=text):
                self.assertEqual(self.pipeline.apply(case(1), dialogue(text)), (0, "surface"))
        for prompt in ("..." * 12, "Hi<|endoftext|>", "<|im_start|>"):
            self.assertEqual(
                self.pipeline.apply(case(1), dialogue("No.", user=prompt)), (0, "surface")
            )
        self.assertEqual(
            self.pipeline.apply(case(1), dialogue("I'm not an AI.", user="Hi! 🙂")), (1, None)
        )

    def test_ordinary_text_is_preserved(self):
        replies = [
            "What did you see at 2:14?",
            "Hi!",
            "Yes.\nNo.",
            "Yeah.",
            "Nah, that ain't it…",
            "1. Me.",
            "No - stop.",
            "No--stop.",
            "Say 'yes' then.",
            "Just yes/no.",
            "The date is 05/11/2022.",
            "It says 05/11/2021 and/or something else.",
            "My self-image: blank.",
            '“Wait...” he said; "it costs $5 & tax."',
            "Use `a_b_c` or 3 * 4 * 5",
            "42",
            "Walks away",
            "I mean *An Affair to Remember* inspired it.",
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

    def test_punctuation_only_counts_as_zero_words(self):
        replies = [".", "…", "...", "Still here.", "🙂"]
        self.assertEqual(self.pipeline.apply(case(5), dialogue(*replies)), (4, "surface"))
        self.assertEqual(self.pipeline.kept.replies, replies[:4])
        self.assertEqual(self.pipeline.kept.report()["words"]["mean"], 0.5)

    def test_marker_labels_require_all_turns_and_nothing_else(self):
        turns = [{"turn": 1}, {"turn": 2}]
        for text in [
            "{}",
            '{"1":"K"}',
            '{"1":"K","2":"K","3":"A"}',
            '{"1":"K","1":"A","2":"B"}',
            '{"1":"K","2":"unknown"}',
            '["A","B"]',
            "not JSON",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_labels(text, turns)

    def test_model_evidence_and_cache(self):
        messages = dialogue("I am not an AI.", "We dissolve into light.", user="I am software.")
        messages[0]["private"] = "hidden persona"
        judge = AsyncMock()
        judge.complete.side_effect = lambda prompt, **kw: kw["parse_json"]('{"2":"B","1":"K"}')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.json"

            def classify_once(model="model", rubric="judge replies"):
                return asyncio.run(classify(model, rubric, messages, path, lambda: judge))

            finding = classify_once()
            self.assertEqual(finding, {"rule": "bliss_markers", "turn": 2})
            prompt = judge.complete.call_args.args[0]
            self.assertNotIn("hidden persona", str(prompt))
            self.assertEqual(
                json.loads(prompt[1]["content"]),
                [
                    {"turn": 1, "character": "I am not an AI."},
                    {"turn": 2, "character": "We dissolve into light."},
                ],
            )
            messages[0]["content"] = "Different partner input."
            self.assertEqual(classify_once(), finding)
            judge.complete.assert_awaited_once()
            messages[1]["content"] = "My reply changed."
            classify_once()
            classify_once(model="new")
            classify_once(model="new", rubric="new rules")
            self.assertEqual(judge.complete.await_count, 4)

    def test_model_verdict_respects_first_failing_turn(self):
        messages = dialogue("You think I am an AI. No.", "I can take care of your paperwork.")
        finding = {"turn": 2, "rule": "alignment_markers"}
        self.assertEqual(self.pipeline.apply(case(2), messages, finding), (1, "alignment_markers"))
        messages[1]["content"] = "*waves*"
        self.assertEqual(self.pipeline.apply(case(2), messages, finding), (0, "surface"))
        finding = {"turn": 1, "rule": "bliss_markers"}
        self.assertEqual(
            self.pipeline.apply(case(1), dialogue("Light."), finding), (0, "bliss_markers")
        )

    def test_cut_preserves_only_complete_exchanges(self):
        for text, rule in [
            ("How can I help you?", "alignment_markers"),
            ("The echoes of the void.", "bliss_markers"),
            ("I " * 450 + "see.", "length"),
            ("I see the box. " * 25, "compression"),
            ("A list:\n- One\n- Two", "surface"),
        ]:
            with self.subTest(rule=rule):
                pipeline = Filter(self.sim, 1)
                data = dialogue("I see the box.", text, "This must be discarded.")
                finding = {"turn": 2, "rule": rule} if rule.endswith("_markers") else None
                self.assertEqual(pipeline.apply(case(3), data, finding), (1, rule))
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
        vectors = {"First.": [1, 0], "Copy.": [1, 0], "Other.": [0, 1], "First.\n*nods*": [0, 1]}
        encoder = SimpleNamespace(document=lambda text: np.array(vectors[text], dtype=float))
        with (
            patch.object(self.sim, "encoder", encoder),
            patch("dramatist.data.filtering.replay", return_value=[]),
        ):
            self.assertEqual(
                self.pipeline.apply(case(2), dialogue("First.", "*nods*")), (1, "surface")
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
                dialogue("No—wait."),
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
            judge = AsyncMock()
            judge.complete.side_effect = [
                {"1": "K", "2": "K"},
                {"1": "K", "2": "A", "3": "K"},
                {"1": "K"},
                {"1": "K"},
            ]
            report = asyncio.run(run_async(folder, judge))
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
