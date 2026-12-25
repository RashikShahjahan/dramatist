"""Offline checks for the Zero corpus generator. No Tinker credentials needed."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from experiments.zero import generate_pretraining as gen
from experiments.zero import pretraining as data


TEXT = (
    "The air vent in the small library made a steady hum all day long. "
    "Mina only noticed the sound when the last reader put down his book. "
    "She switched off the light and went to fetch her coat. "
    "At the door she heard a second noise coming from the upstairs office."
)
THOUGHT = "I hear the hum even when I sit dead still. The ventilation does all the work."


class ZeroPretraining(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.prompts = data.Prompts()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name) / "run"
        self.source = Path(folder.name) / data.FILENAME
        self.source.write_text("<|endoftext|>\n".join(
            TEXT.replace("Mina", f"Reader {i}") for i in range(20)
        ))
        self.simulator = data.matcher(keywords_only=True)

    def test_v2_train_only_and_checksum(self):
        with patch("huggingface_hub.hf_hub_download", return_value=str(self.source)) as fetch:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                data.source_file(None)
            fetch.assert_called_once_with(
                "roneneldan/TinyStories", "TinyStoriesV2-GPT4-train.txt", repo_type="dataset"
            )

    def test_preserves_multiline_stories_and_deduplicates_whole_text(self):
        original = TEXT.replace("Mina", '\n"Mina!"')
        other = original.replace("upstairs", "downstairs")
        raw = "<|endoftext|>".join(["", original, other, original.upper(), ""])
        self.source.write_text(raw)
        selected = list(data.sample_stories(self.source, 42, 2))
        self.assertEqual({t.casefold() for _, t in selected}, {original.casefold(), other.casefold()})
        self.assertEqual(selected, list(data.sample_stories(self.source, 42, 2)))
        with self.assertRaisesRegex(ValueError, "Only 2"):
            list(data.sample_stories(self.source, 42, 3))

    def test_match_only_selected_prefixes(self):
        with patch.object(self.simulator, "step", wraps=self.simulator.step) as step:
            rows = list(data.slots(self.source, 60707, 20, self.simulator))
        self.assertEqual(len({r["id"] for r in rows}), 20)
        self.assertEqual(Counter(r["split"] for r in rows), {"train": 16, "validation": 2, "test": 2})
        annotated = [r for r in rows if r["annotated"]]
        self.assertEqual(len(annotated), 2)
        self.assertEqual(step.call_count, 2)
        edges = {frozenset(pair) for pair in self.prompts.graph["edges"]}
        for row, call in zip(annotated, step.call_args_list, strict=True):
            self.assertEqual(call.args[1], row["text"][:row["cut"]])
            self.assertNotIn("upstairs office", call.args[1])
            for a, b in zip(row["path"], row["path"][1:]):
                self.assertIn(frozenset((a, b)), edges)

    def annotated(self):
        return next(r for r in data.slots(self.source, 60707, 10, self.simulator) if r["annotated"])

    def test_offline_plan_and_resume(self):
        args = SimpleNamespace(**gen.DEFAULTS, source=self.source, output=self.output, resume=False)
        args.limit = 16
        args.keywords_only = True
        original = gen.prepare(args)
        self.assertEqual(original["model"], "thinkingmachines/Inkling-2-Mini:peft:65536:free")
        batches = [rows for _, rows in gen.batches(self.output)]
        self.assertEqual(sum(map(len, batches)), 16)
        self.assertEqual(sum(row["annotated"] for batch in batches for row in batch), 2)
        for rows in batches:
            self.assertEqual(len({(r["split"], r["annotated"]) for r in rows}), 1)
        args.resume = True
        args.limit = None
        args.source = None
        args.keywords_only = None
        with patch.object(data, "source_file", side_effect=AssertionError):
            self.assertEqual(original, gen.prepare(args))
        args.seed += 1
        with self.assertRaises(ValueError):
            gen.prepare(args)

    def test_id_matching(self):
        reply = '{"items":[{"id":"2","verdict":"voice"},{"id":"0","verdict":"keep"}]}'
        self.assertEqual(gen.parse(reply, 3), [{"verdict": "keep"}, {}, {"verdict": "voice"}])
        with self.assertRaises(ValueError):
            gen.parse('{"items":[{"id":"0"},{"id":"0"}]}', 2)

    async def test_plain_story_never_reaches_sampler(self):
        self.output.mkdir()
        row = dict(id="v2-1", split="train", annotated=False, text=TEXT)
        (self.output / "batches.jsonl").write_text(gen.line([row]) + "\n")
        sampler = AsyncMock()
        await gen.generate(self.output, {"attempts": 2}, self.prompts, 1, sampler)
        sampler.connect.assert_not_awaited()
        sampler.sample.assert_not_awaited()
        gen.export(self.output)
        stream = json.loads((self.output / "train.streams.jsonl").read_text())
        self.assertEqual(stream["context"], "<doc>")
        self.assertEqual(stream["target"], TEXT + "<end>")

    async def test_rejected_annotation_retains_original_story(self):
        self.output.mkdir()
        row = self.annotated()
        (self.output / "batches.jsonl").write_text(gen.line([row]) + "\n")
        sampler = AsyncMock()
        sampler.sample.return_value = ([{"reflection": "Too short."}], {})
        await gen.generate(self.output, {"attempts": 1}, self.prompts, 1, sampler)
        gen.export(self.output)
        stream = json.loads((self.output / (row["split"] + ".streams.jsonl")).read_text())
        self.assertEqual(stream["target"], row["text"] + "<end>")
        rejected = json.loads((self.output / "rejected.jsonl").read_text())
        self.assertEqual(rejected["errors"], ["reflection/thought_length"])

    def test_spoiler_retries_only_the_reflection(self):
        slot = self.annotated()
        row = dict(slot, stage="reflection", round=0, errors=[])
        seen = set()
        cut = row["cut"]
        self.assertIn(cut, data.boundaries(slot["text"]))
        gen.advance(row, {"reflection": THOUGHT}, self.prompts, seen, 3)
        gen.advance(row, {"verdict": "spoiler"}, self.prompts, seen, 3)
        self.assertEqual(row["stage"], "reflection")
        self.assertNotIn("reflection", row)
        self.assertEqual((row["text"], row["cut"]), (slot["text"], cut))

    def test_rejects_extra_prose_and_direct_address(self):
        item = {"prefix": "An unrelated story.", "reflection": THOUGHT}
        self.assertEqual(data.validate("reflection", item, []), "format")
        item = {"reflection": THOUGHT + " Can you hear it too?"}
        self.assertEqual(data.validate("reflection", item, []), "thought_voice")

    async def test_resume_keeps_continuation_private_and_scores_document_once(self):
        self.output.mkdir()
        slot = self.annotated()
        (self.output / "batches.jsonl").write_text(gen.line([slot]) + "\n")
        sampler = AsyncMock()
        sampler.sample.side_effect = [
            ([{"reflection": THOUGHT}], {}),
            RuntimeError("interrupt"),
        ]
        args = self.output, {"attempts": 3}, self.prompts, 1, sampler
        with self.assertRaises(ExceptionGroup):
            await gen.generate(*args)
        thought, _ = sampler.sample.await_args_list
        self.assertEqual(thought.args[0], "reflection")
        self.assertEqual(set(thought.args[2][0]), {"id", "prefix", "cards", "angle"})
        prefix = thought.args[2][0]["prefix"]
        self.assertTrue(slot["text"].startswith(prefix))
        self.assertNotIn("upstairs office", str(thought.args))
        sampler.sample.reset_mock()
        sampler.sample.side_effect = [([{"verdict": "keep"}], {})]
        await gen.generate(*args)
        (review,) = sampler.sample.await_args_list
        self.assertEqual(review.args[0], "review")
        self.assertEqual(review.args[2][0]["reflection"], THOUGHT)
        self.assertEqual(prefix + review.args[2][0]["continuation"], slot["text"])
        gen.export(self.output)
        path = self.output / (slot["split"] + ".streams.jsonl")
        source, reflection = map(json.loads, path.read_text().splitlines())
        self.assertEqual(source["context"], "<doc>")
        self.assertEqual(source["target"], slot["text"] + "<end>")
        self.assertEqual(reflection["context"], "<doc>" + prefix + "<zero>")
        self.assertEqual(reflection["branch"], "zero")
        self.assertEqual(reflection["target"], THOUGHT + "<end>")
        sampler.connect.reset_mock()
        await gen.generate(*args)
        sampler.connect.assert_not_awaited()
