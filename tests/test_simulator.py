"""Offline tests for the Zero simulator. No checkpoint, network or Metal required."""

import io
import itertools
import json
import random
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock, patch

from dramatist.cli.simulate import main
from dramatist.simulation.character import (
    CHARACTER,
    CharacterSimulator,
    Config,
    State,
    sample_length,
)

COLD = Config(keywords_only=True, initial_nodes=0, initial_mood_std=0)


class TestSimulator(unittest.TestCase):
    def test_teacher_prompt_stays_private(self):
        sim = CharacterSimulator(config=COLD)
        history = [{"role": "user", "content": "Box?"}]
        first = sim.step(sim.initialize(), history[-1]["content"])
        self.assertEqual(first.messages(history)[0]["content"], first.system_prompt)
        history.extend(
            [
                {"role": "assistant", "content": "White plastic."},
                {"role": "user", "content": "What about the photograph?"},
            ]
        )
        second = sim.step(first.state, history[-1]["content"])
        messages = second.messages(history)
        self.assertEqual(messages[0], {"role": "system", "content": second.system_prompt})
        self.assertEqual(messages[1:], history)
        self.assertEqual([m["role"] for m in history], ["user", "assistant", "user"])
        with self.assertRaises(ValueError):
            first.messages(history)
        with self.assertRaises(ValueError):
            second.messages(messages)

    def test_replay_and_prompt(self):
        sim = CharacterSimulator(config=Config(keywords_only=True))
        self.assertEqual(len(sim.ids), 117)
        self.assertEqual(sum(map(len, sim.neighbours)), 596)
        self.assertEqual(sim.moods.any(axis=1).sum(), 81)
        state = sim.initialize(42)
        self.assertNotEqual(state, sim.initialize(43))
        first = sim.step(state, "Is that Negazione?")
        self.assertEqual(state, sim.initialize(42))
        self.assertEqual(first, sim.step(state, "Is that Negazione?"))
        restored = State(**json.loads(json.dumps(asdict(first)))["state"])
        second = sim.step(restored, "Read the signature.")
        self.assertEqual(second, sim.step(first.state, "Read the signature."))
        self.assertEqual(second.state.turn, 2)
        self.assertNotIn("Read the signature.", second.system_prompt)
        for filename in ("core.md", "style.md"):
            self.assertIn((CHARACTER / filename).read_text(), second.system_prompt)
        for i, key in enumerate(sim.ids):
            self.assertEqual(
                second.system_prompt.count(sim.descriptions[i]), int(key in second.rendered)
            )
        self.assertIn(f"about {second.target_words} word", second.system_prompt)

    def test_keyword_spread_decay(self):
        sim = CharacterSimulator(config=replace(COLD, mood_gain=0, retention=0.5, spread=0.25))
        first = sim.step(sim.initialize(), "BOX. Box. A mailbox.")
        self.assertEqual(first.keywords, ["box"])
        activation = first.state.activation
        self.assertAlmostEqual(activation["box"], 0.75)
        self.assertAlmostEqual(activation["world"], 0.25 / 23)
        self.assertEqual(activation["tooth"], 0)
        self.assertAlmostEqual(sum(activation.values()), 1)
        second = sim.step(first.state, "mailbox")
        self.assertEqual(second.keywords, [])
        self.assertAlmostEqual(sum(second.state.activation.values()), 0.5)

    def test_walk_edges_and_repeated_render(self):
        sim = CharacterSimulator(config=replace(COLD, walks=3))
        for message in ("...", "Box", "World", "Negazione"):
            turn = sim.step(sim.initialize(), message)
            self.assertEqual(len(turn.walks), 3)
            for path in turn.walks:
                self.assertEqual(len(path), 5)
                if turn.hot:
                    self.assertIn(path[0], turn.hot)
                for a, b in itertools.pairwise(path):
                    self.assertIn(sim.index[b], sim.neighbours[sim.index[a]])
            self.assertEqual(
                turn.rendered, list(dict.fromkeys(itertools.chain.from_iterable(turn.walks)))
            )
        other = CharacterSimulator(config=COLD)
        self.assertEqual(turn.base_words, other.step(other.initialize(), message).base_words)

    def test_semantic_retrieval_and_uptake(self):
        # Use orthogonal vectors for unrelated text, a label and a description.
        def encode(texts):
            vectors = []
            for text in texts:
                if text in ("Signature", "Who signed it?", "His autograph."):
                    vectors.append([2, 0, 0])
                elif text.startswith("Somebody signed") or text == "Penmanship.":
                    vectors.append([0, 3, 0])
                elif text == "Hmm.":
                    vectors.append([-1, 0, 0])
                else:
                    vectors.append([0, 0, 1])
            return vectors

        encoder = Mock(side_effect=encode)
        config = replace(COLD, keywords_only=False, steps=0)
        sim = CharacterSimulator(config=config, encoder=encoder)
        turn = sim.step(sim.initialize(), "Who signed it? Hmm.")
        self.assertEqual(turn.keywords, [])
        self.assertEqual(turn.rendered, ["signature"])
        self.assertEqual(turn.similarities["signature"], 1)
        self.assertEqual(sim.uptake(turn, "His autograph."), ["signature"])
        self.assertEqual(sim.uptake(turn, "Box."), [])
        self.assertEqual(sim.uptake(turn, ""), [])
        self.assertEqual(sim.step(sim.initialize(), "Penmanship.").hot, ["signature"])
        self.assertEqual(encoder.call_count, 5)  # node vectors built just once

    def test_mood_feedback_and_neutral_decay(self):
        sim = CharacterSimulator(config=replace(COLD, steps=0, spread=0, mood_inertia=0.5))
        state = sim.initialize()
        turn = sim.step(state, "World")
        self.assertEqual((turn.state.valence, turn.state.arousal), (-0.5, 0.5))
        self.assertIn("irritated and restless", turn.system_prompt)
        positive = replace(state, valence=1, arousal=-1)
        opposed = sim.step(positive, "World")
        self.assertLess(opposed.state.activation["world"], turn.state.activation["world"])
        neutral = sim.step(positive, "Box")
        self.assertEqual(neutral.state.valence, sim.config.neutral_retention)
        self.assertEqual(sim.uptake(neutral, "A BOX."), ["box"])
        self.assertEqual(sim.uptake(neutral, "Boxing."), [])

    def test_published_length_settings(self):
        rng = Mock()
        rng.choices.return_value = [(25, 50)]
        rng.randint.return_value = 40
        self.assertEqual(sample_length(rng, -1), (40, 20))
        rng.choices.assert_called_once_with(
            ((1, 5), (6, 20), (25, 50), (60, 120), (150, 300)), weights=(30, 30, 20, 10, 10)
        )
        rng.randint.assert_called_once_with(25, 50)
        self.assertEqual(sample_length(rng, 1), (40, 60))
        self.assertEqual(sample_length(rng, 0), (40, 40))
        for seed in range(100):
            self.assertGreaterEqual(sample_length(random.Random(seed), -1)[1], 1)

    def test_invalid_settings(self):
        for bad in [
            {"retention": 1.1},
            {"spread": -0.2},
            {"walk_temperature": 0},
            {"walks": 0},
            {"steps": 1.5},
            {"initial_nodes": -1},
            {"mood_source": "other"},
            {"semantic_ceiling": 0.2},
            {"hot_threshold": float("nan")},
            {"keywords_only": "no"},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Config(**bad)

    def test_cli_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text('{"initial_nodes":0,"steps":0,"retention":0}')
            path = Path(directory) / "transcript.json"
            path.write_text(
                json.dumps(
                    {
                        "case": {"character_seed": 718},
                        "messages": [
                            {"role": "user", "content": "Box?"},
                            {"role": "assistant", "content": "Box. Teeth. Signature."},
                            {"role": "user", "content": "Negazione?"},
                        ],
                    }
                )
            )
            argv = [
                "dramatist simulate",
                "--keywords-only",
                "--config",
                str(config),
                "--json",
                "--transcript",
                str(path),
            ]
            with patch("sys.argv", argv), patch("sys.stdout", new_callable=io.StringIO) as out:
                main()
            header, first, second = map(json.loads, out.getvalue().splitlines())
            self.assertEqual(header["config"]["retention"], 0)
            self.assertEqual(header["initial_state"]["seed"], 718)
            self.assertEqual(header["initial_state"]["turn"], 0)
            self.assertEqual(first["uptake"], ["box"])
            self.assertEqual(second["keywords"], ["turtle"])
            self.assertEqual(second["state"]["activation"]["signature"], 0)
            self.assertIsNone(second["uptake"])
