"""Offline checks for the Zero corpus generator. No Tinker credentials needed."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from experiments.zero import generate_pretraining as gen
from experiments.zero import pretraining as data

TEXT = (
    "The air vent in the small library made a steady hum all day long. "
    "Mina only noticed the sound when the last reader put down his book. "
    "She switched off the light and went to fetch her coat. "
    "At the door she heard a second noise coming from the upstairs office."
)
THOUGHT = "I like a quiet library."
ANNOTATION = {"analysis": "Quiet suits him [6.6].", "reflection_1p": THOUGHT+" [6.6]",
                  "reflection_3p": "Zero likes quiet libraries [6.6]."}
KEEP = {"scores_1p": [5, 4, 4, 3], "scores_3p": [4, 4, 4, 4]}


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
        raw = f"<|endoftext|>{original}<|endoftext|>{other}<|endoftext|>{original.upper()}<|endoftext|>"
        self.source.write_text(raw)
        selected = list(data.sample_stories(self.source, 42, 2))
        self.assertEqual({t.casefold() for _, t in selected}, {original.casefold(), other.casefold()})
        self.assertEqual(selected, list(data.sample_stories(self.source, 42, 2)))
        with self.assertRaisesRegex(ValueError, "Only 2"):
            list(data.sample_stories(self.source, 42, 3))

    def test_sampling_and_prompt_isolation(self):
        rows = data.stories(self.source, 60707, 20, 2)
        self.assertEqual(rows, data.stories(self.source, 60707, 20, 2))
        self.assertEqual(len({r["id"] for r in rows}), 20)
        self.assertEqual(Counter(r["split"] for r in rows), {"train": 16, "validation": 2, "test": 2})
        labels = {r["id"]: ["3.4"] if i % 2 else [] for i, r in enumerate(rows)}
        selection = data.select(labels, 2, 60707)
        chosen = [dict(r, **selection[r["id"]]) for r in rows if r["id"] in selection]
        self.assertEqual(len(chosen), 2)
        self.assertEqual(len(self.prompts.articles), 32)
        for r in chosen:
            self.assertTrue(0 < r["cut"] < len(r["text"]))
            for stage in ("classify", *gen.STAGES):
                system, items = self.prompts.request(stage, [dict(r, **ANNOTATION)])
                self.assertIn("**[5.4]**", system)
                self.assertEqual(items[0]["prefix"], r["text"][:r["cut"]])
                self.assertNotIn("upstairs office", str(items))
                self.assertNotIn("path", items[0])
                self.assertNotIn("text", items[0])
        with self.assertRaises(ValueError):
            self.prompts.request("reflection", [next(r for r in rows if not r["annotated"])])

    def test_selection_and_short_documents(self):
        self.source.write_text("<|endoftext|>".join(
            [f"Please help me. Why was it locked? End {i}." for i in range(5)] +
            [f"A cat ran {i}. It sat." for i in range(94)] + ["One sentence."]))
        rows = data.stories(self.source, 14, 100, 10)
        labels = {r["id"]: ["2.2"] if i % 2 else [] for i, r in enumerate(rows) if r["cut"]}
        chosen = data.select(labels, 10, 14)
        self.assertEqual(Counter(r["selection"] for r in chosen.values()),
                         {"relevant": 5, "ordinary": 5})
        self.assertEqual(chosen, data.select(dict(reversed(list(labels.items()))), 10, 14))
        self.assertEqual(len(data.select({k: [] for k in labels}, 10, 14)), 10)
        self.assertFalse(next(r for r in rows if r["text"] == "One sentence.")["annotated"])
        with self.assertRaisesRegex(ValueError, "interior"):
            data.stories(self.source, 14, 100, 100)

    def annotated(self):
        row = data.stories(self.source, 60707, 10, 1)[0]
        row.update(data.select({row["id"]: []}, 1, 42)[row["id"]])
        return row

    def test_offline_plan_and_resume(self):
        args = SimpleNamespace(**gen.DEFAULTS, source=self.source, output=self.output, resume=False)
        args.limit = 16
        original = gen.prepare(args)
        self.assertEqual(original["recipe"], "zero-sol-astra-v1")
        self.assertEqual(original["models"], {
            "classify": "gpt-6.2-sol", "verify": "gpt-6.3-astra",
            "reflection": "gpt-6.2-sol", "review": "gpt-6.3-astra",
        })
        self.assertEqual(original["dispatch"], "codex")
        expected_prompts = {
            "classifier": "classifier-sol-focus.md",
            "verifier": "article-verifier.md",
            "writer": "reflection-writer-sol-precision.md",
            "ordinary_writer": "reflection-writer-sol-cadence.md",
        }
        for name, filename in expected_prompts.items():
            self.assertEqual(original[name], (data.CHARACTER / filename).read_text())
        batches = [rows for _, rows in gen.batches(self.output)]
        self.assertEqual(sum(map(len, batches)), 16)
        self.assertEqual(original["annotations"], 2)
        self.assertFalse(any(row["annotated"] for batch in batches for row in batch))
        for rows in batches:
            self.assertEqual(len({(r["split"], r["annotated"]) for r in rows}), 1)
        args.resume = True
        args.limit = None
        args.source = None
        with patch.object(data, "source_file", side_effect=AssertionError):
            self.assertEqual(original, gen.prepare(args))
        args.seed += 1
        with self.assertRaises(ValueError):
            gen.prepare(args)

    def test_writer_override_is_frozen_and_isolated(self):
        writer = self.source.with_suffix(".md")
        writer.write_text("Only the writer sees this")
        args = SimpleNamespace(**gen.DEFAULTS, source=self.source, output=self.output,
                               writer=writer, resume=False)
        args.limit = 8
        original = gen.prepare(args)
        args.resume = True
        writer.write_text("An incompatible change")
        with self.assertRaisesRegex(ValueError, "Plan"):
            gen.prepare(args)
        args.writer = None
        resumed = gen.prepare(args)
        self.assertEqual(original, resumed)
        prompts = gen.plan_prompts(resumed)
        self.assertEqual(prompts.instructions["reflection"], "Only the writer sees this")
        self.assertEqual(prompts.instructions["review"], self.prompts.instructions["review"])
        self.assertEqual(prompts.reference, self.prompts.reference)

    async def test_mixed_batch_routes_ordinary_writer_only(self):
        rows = data.stories(self.source, 60707, 2, 2)
        labels = {rows[0]["id"]: [], rows[1]["id"]: ["4.3"]}
        chosen = data.select(labels, 2, 42)
        for row in rows:
            row.update(chosen[row["id"]])
        self.output.mkdir()
        (self.output / "batches.jsonl").write_text(gen.line(rows) + "\n")
        sampler = AsyncMock()
        sampler.sample.side_effect = [
            ([ANNOTATION.copy()], {}), ([KEEP], {}),
            ([dict(ANNOTATION, reflection_1p="That small hum suits me [6.6].")], {}),
            ([KEEP], {}),
        ]
        plan = {"attempts": 1, "ordinary_writer": "ORDINARY ONLY"}
        await gen.generate(self.output, plan, self.prompts, 1, sampler)
        calls = sampler.sample.await_args_list
        self.assertEqual([call.args[0] for call in calls],
                         ["reflection", "review", "reflection", "review"])
        self.assertTrue(calls[0].args[1].endswith("ORDINARY ONLY"))
        self.assertEqual(calls[2].args[2][0]["possible_articles"], ["4.3"])
        for call in calls[1:]:
            self.assertNotIn("ORDINARY ONLY", call.args[1])
        self.assertEqual(calls[1].args[1], calls[3].args[1])

    def test_id_matching(self):
        reply = '{"items":[{"id":"2","verdict":"voice"},{"id":"0","verdict":"keep"}]}'
        self.assertEqual(gen.parse(reply, 3), [{"verdict": "keep"}, {}, {"verdict": "voice"}])
        with self.assertRaises(ValueError):
            gen.parse('{"items":[{"id":"0"},{"id":"0"}]}', 2)

    async def test_zero_annotations_never_reaches_sampler(self):
        self.output.mkdir()
        row = {"id": "v2-1", "split": "train", "annotated": False, "text": TEXT}
        (self.output / "batches.jsonl").write_text(gen.line([row]) + "\n")
        sampler = AsyncMock()
        await gen.generate(self.output, {"attempts": 2}, self.prompts, 1, sampler)
        sampler.connect.assert_not_awaited()
        sampler.sample.assert_not_awaited()
        gen.export(self.output)
        stream = json.loads((self.output / "train.streams.jsonl").read_text())
        self.assertEqual(stream["context"], "<doc>")
        self.assertEqual(stream["target"], TEXT + "<end>")

    async def test_rejected_reflection_retains_document(self):
        self.output.mkdir()
        row = self.annotated()
        (self.output / "batches.jsonl").write_text(gen.line([row]) + "\n")
        sampler = AsyncMock()
        sampler.sample.side_effect = [
            ([ANNOTATION.copy()], {}), ([dict(KEEP, scores_3p=[2, 5, 5, 5])], {})
        ]
        await gen.generate(self.output, {"attempts": 1}, self.prompts, 1, sampler)
        gen.export(self.output)
        result = json.loads((self.output / (row["split"] + ".jsonl")).read_text())
        self.assertFalse(result["annotated"])
        self.assertNotIn("reflection", result)
        self.assertNotIn("last_candidate", result)
        self.assertEqual(result["text"], row["text"])
        rejected = json.loads((self.output / "rejected.jsonl").read_text())
        self.assertEqual(rejected["errors"], ["review/low_score"])

    async def test_checkpoint_retry_and_loss_targets(self):
        self.output.mkdir()
        slot = self.annotated()
        (self.output / "batches.jsonl").write_text(gen.line([slot]) + "\n")
        sampler = AsyncMock()
        sampler.sample.side_effect = [([ANNOTATION.copy()], {}), RuntimeError("offline")]
        run = self.output, {"attempts": 3}, self.prompts, 1, sampler
        with self.assertRaises(ExceptionGroup):
            await gen.generate(*run)
        sampler.sample.reset_mock()
        sampler.sample.side_effect = [
            ([dict(KEEP, scores_1p=[4, 3, 4, 4])], {}), ([ANNOTATION.copy()], {}), ([KEEP], {})
        ]
        await gen.generate(*run)
        self.assertEqual([c.args[0] for c in sampler.sample.await_args_list],
                         ["review", "reflection", "review"])
        gen.export(self.output)
        path = self.output / (slot["split"] + ".streams.jsonl")
        first, second = map(json.loads, path.read_text().splitlines())
        self.assertEqual(first["context"], "<doc>")
        self.assertEqual(first["target"], slot["text"] + "<end>")
        self.assertEqual(second["context"], "<doc>" + slot["text"][:slot["cut"]] + "<zero>")
        self.assertEqual(second["target"], THOUGHT + "<end>")
        self.assertNotIn(ANNOTATION["reflection_3p"], path.read_text())
        self.assertNotIn("[6.6]", path.read_text())
        sample = json.loads((self.output / "samples.jsonl").read_text())
        self.assertEqual(sample["articles"], ["6.6"])
        self.assertEqual(sample["reflection_1p"], ANNOTATION["reflection_1p"])
        self.assertEqual(sample["scores"]["reflection_3p"]["voice"], 4)
        sampler.connect.reset_mock()
        await gen.generate(*run)
        sampler.connect.assert_not_awaited()

    def test_article_checks(self):
        def check(**updates):
            return data.validate("reflection", dict(ANNOTATION, **updates), self.prompts.articles)
        self.assertIsNone(check())
        self.assertEqual(check(analysis="A claim [7.1]."), "citation")
        self.assertEqual(check(reflection_1p="My own opinion [1.2]."), "citation_mismatch")
        self.assertEqual(check(reflection_3p="Zero prefers it."), "citation_mismatch")
        self.assertEqual(check(reflection_3p="Zero prefers it [X.Y]."), "citation")
        self.assertEqual(check(reflection_3p="I like quiet [6.6]."), "third_person")
        self.assertEqual(check(reflection_1p="I like this. What happened. [6.6]"), "question")
        item = {"analysis": "Two themes [4.2, 3.4].", "reflection_1p": "One witness [4.2][3.4].",
                    "reflection_3p": "Zero counts a single witness. [3.4,4.2]"}
        self.assertIsNone(data.validate("reflection", item, self.prompts.articles))
        self.assertEqual(item["reflection"], "One witness.")
        self.assertEqual(item["articles"], ["3.4", "4.2"])

    def test_no_pronoun_or_word_limit(self):
        long_thought = (
            "Those two spent the whole morning sorting the toys into neat piles. "
            "First thing the dog does is carry off a ball. "
            "All that work and nobody thought to put the balls out of reach."
        )
        for text in ("Fair enough.", long_thought):
            item = {"analysis": "Ordinary play.", "reflection_1p": text, "reflection_3p": "Zero approves."}
            self.assertIsNone(data.validate("reflection", item, self.prompts.articles))
            self.assertEqual(item["articles"], [])

    def test_two_voice_thresholds(self):
        for voice in ("scores_1p", "scores_3p"):
            for scores in ([5, 5, 5, 2], [4, 4, 4, 3]):
                item = dict(KEEP, **{voice: scores})
                self.assertEqual(data.validate("review", item, {}), "low_score")
            for invalid in ([], [5, 5, 5, 6], [True, 5, 5, 5]):
                self.assertEqual(data.validate("review", dict(KEEP, **{voice: invalid}), {}), "format")
        self.assertIsNone(data.validate("review", KEEP, {}))
        self.assertEqual(data.validate("review", {"scores_1p": [5]*4}, {}), "format")
        # Average across voices rather than requiring four in each.
        self.assertIsNone(data.validate("review", {"scores_1p": [3]*4, "scores_3p": [5]*4}, {}))

    def test_guidelines_and_blind_review(self):
        row = dict(self.annotated(), **ANNOTATION)
        for stage in gen.STAGES:
            system, items = self.prompts.request(stage, [row])
            self.assertIn("Reading cues for Zero", system)
            self.assertIn("Who chose the name?", system)
        self.assertEqual(set(items[0]), {"id", "prefix", *data.VOICES})
        self.assertNotIn(ANNOTATION["analysis"], system)

    def test_retry_hint_only_goes_to_writer(self):
        row = dict(self.annotated(), **ANNOTATION)
        row["errors"] = ["review/low_score", "reflection/citation_mismatch"]
        _, items = self.prompts.request("reflection", [row])
        self.assertEqual(items[0]["retry_hint"], data.RETRY_HINTS["citation_mismatch"])
        _, items = self.prompts.request("review", [row])
        self.assertNotIn("retry_hint", items[0])

    def test_duplicates_and_malformed_review(self):
        row = dict(self.annotated(), stage="reflection", round=0, errors=[])
        gen.advance(row, ANNOTATION.copy(), self.prompts, set(), 4)
        gen.advance(row, {}, self.prompts, set(), 4)
        self.assertEqual(row["stage"], "review")
        self.assertEqual(row["reflection"], THOUGHT)
        gen.advance(row, KEEP, self.prompts, {gen.fingerprint(THOUGHT)}, 4)
        self.assertEqual(row["stage"], "reflection")
        self.assertNotIn("reflection_3p", row)

    async def test_classifier_resume_and_retries(self):
        args = SimpleNamespace(**gen.DEFAULTS, source=self.source, output=self.output, resume=False)
        args.limit = 4
        args.annotations = 2
        plan = gen.prepare(args)
        sampler = AsyncMock()
        sampler.sample.side_effect = [
            ([{"articles": ["3.3"]}, {"articles": []}, {"articles": ["99.9"]}, {}], {}),
            ([{"articles": []}, {"articles": []}], {}),
            ([{"articles": ["4.3"]}], {}),
        ]
        prompts = gen.plan_prompts(plan)
        await gen.classify(self.output, plan, prompts, 1, sampler)
        first, retry, verify = sampler.sample.await_args_list
        self.assertEqual(first.args[0], "classify")
        self.assertEqual(len(retry.args[2]), 2)
        self.assertEqual(verify.args[0], "verify")
        self.assertEqual(verify.args[2], [first.args[2][0]])
        self.assertEqual(set(verify.args[2][0]), {"id", "prefix"})
        self.assertNotIn("upstairs office", str(first.args))
        selection = json.loads((self.output / "selection.json").read_text())
        self.assertEqual(selection["relevant"], 1)
        self.assertEqual(selection["corrected"], 1)
        self.assertEqual(selection["selected_ordinary"], 1)
        self.assertEqual(selection["selected_relevant"], 1)
        sampler.reset_mock()
        await gen.classify(self.output, plan, prompts, 1, sampler)
        sampler.connect.assert_not_awaited()
        sampler.sample.assert_not_awaited()
        selected = [r for _, batch in gen.batches(self.output) for r in batch if r["annotated"]]
        self.assertEqual(len(selected), 2)
        self.assertEqual({r["stage"] for r in selected}, {"reflection"})

    async def test_invalid_classifier_never_defaults_to_ordinary(self):
        args = SimpleNamespace(**gen.DEFAULTS, source=self.source, output=self.output, resume=False)
        args.limit, args.annotations, args.attempts = 1, 1, 1
        sampler = AsyncMock()
        sampler.sample.return_value = ([{"articles": ["9.9"]}], {})
        with self.assertRaises(ExceptionGroup):
            await gen.generate(self.output, gen.prepare(args), self.prompts, 1, sampler)
        self.assertFalse((self.output / "selection.json").exists())

    async def test_sampler_has_no_assistant_prefill(self):
        sampler = gen.Sampler()
        sampler.renderer = Mock(stop=[1])
        sampler.renderer.encode.return_value = [12, 34]
        sampler.renderer.decode.return_value = '{"items":[{"id":"0","reflection":"Fair enough."}]}'
        sampler.types = Mock()
        sampler.client = AsyncMock()
        seq = SimpleNamespace(tokens=[56], stop_reason="stop")
        sampler.client.sample.return_value = SimpleNamespace(sequences=[seq])
        for seed in (42, 43):
            result, _ = await sampler.sample("reflection", "system", [{"id": "0"}], seed)
            self.assertEqual(result, [{"reflection": "Fair enough."}])
        for call in sampler.renderer.encode.call_args_list:
            messages, prefill = call.args
            self.assertEqual(prefill, "")
            self.assertEqual([m["role"] for m in messages], ["system", "user"])

    def test_unprefilled_json_envelopes_still_require_ids(self):
        item = dict(id="0", **ANNOTATION)
        for payload in (item, [item], {"items": [item]}):
            for raw in (gen.line(payload), "```json\n" + gen.line(payload) + "\n```"):
                self.assertEqual(gen.parse(raw, 1), [ANNOTATION])
        for invalid in (ANNOTATION, dict(item, id="9"), [item, item]):
            with self.assertRaises(ValueError):
                gen.parse(gen.line(invalid), 1)
        with self.assertRaises(ValueError):
            gen.parse(gen.line(item), 2)
