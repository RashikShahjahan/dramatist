"""Offline checks across the CLI, profile loader and saved runs."""

import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from dramatist.common.profiles import CHARACTER, PARTNER, read_json
from dramatist.common.records import matches, record_path, save
from dramatist.data.filtering import run_async
from dramatist.evaluation.scenarios import Benchmark
from dramatist.simulation.partner import Partner, Profile


class TestProfiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.character = shutil.copytree(CHARACTER, self.root / "sample")
        self.partner = shutil.copytree(PARTNER, self.root / "visitor")
        self.people = self.root / "people.jsonl"
        self.people.write_text('{"persona":"Painter"}\n')
        save(
            self.character / "character.json",
            {
                "name": "Mira",
                "pronouns": {"subject": "she", "possessive": "her", "object": "her"},
            },
        )
        (self.character / "prompt.md").write_text("Mira feels {mood}.")
        (self.character / "control.md").write_text("A painter.")
        (self.character / "evaluation/rubric.md").write_text("Assess Mira. {control}")
        (self.partner / "system.md").write_text("Visitor with goal {goal}")
        save(self.partner / "attitudes.json", ["Curious"])

    def cli(self, *args):
        return subprocess.check_output([sys.executable, "-m", "dramatist", *args], text=True)

    def test_help_without_model_backends(self):
        for command in ("train", "evaluate", "interpret", "generate", "benchmark", "verify"):
            with self.subTest(command=command):
                help_text = self.cli(command, "--help")
                self.assertIn(f"dramatist {command}", help_text)
                if command == "train":
                    self.assertIn("Olmicro base size (default: 275m)", help_text)

    def test_sft_evaluation_preview_resumes_offline(self):
        folder = self.root / "eval"
        args = (
            "evaluate",
            "--model",
            self.root / "epoch-1",
            "--no-prompt",
            "--personas",
            self.people,
            "--conversations",
            "4",
            "--turns",
            "2",
            "--output",
            folder,
            "--plan-only",
        )
        self.cli(*args)
        self.cli(*args, "--resume")
        plan = read_json(folder / "plan.json")
        self.assertEqual(len(plan["cases"]), 4)
        self.assertEqual(plan["settings"]["turns"], 2)
        self.assertIsNone(plan["system"])

    def test_simulate_and_evaluate(self):
        trace = self.cli(
            "simulate", "--character", self.character, "--keywords-only", "--json", "Hi"
        )
        self.assertTrue(json.loads(trace.splitlines()[1])["system_prompt"].startswith("Mira feels"))
        benchmark = Benchmark(self.character, self.partner)
        self.assertEqual(benchmark.rubric, "Assess Mira. A painter.")
        self.assertIn("what she says", benchmark.partner)

    def test_generate_replay_and_filter(self):
        folder = self.root / "run"
        args = (
            "generate",
            "--character",
            self.character,
            "--partner-profile",
            self.partner,
            "--personas",
            self.people,
            "--plan-only",
            "--keywords-only",
            "--output",
            folder,
        )
        self.cli(*args)
        self.cli(*args, "--resume")
        plan = read_json(folder / "plan.json")
        case = plan["cases"][0]
        self.assertEqual(case["attitude"], "Curious")
        speaker = Partner.from_goal(case, "chat", Profile(self.partner))
        self.assertEqual(speaker.system, "Visitor with goal chat")
        messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}]
        save(record_path(folder, case), {"case": case, "messages": messages * case["exchanges"]})
        judge = AsyncMock()
        judge.complete.return_value = {str(i + 1): "K" for i in range(case["exchanges"])}
        asyncio.run(run_async(folder, judge))
        self.cli("filter", folder)  # The CLI must reuse the cached verdict offline.
        self.assertIn("Mira", (folder / "filtered/review.html").read_text())
        (self.partner / "system.md").write_text("Changed")
        with self.assertRaises(subprocess.CalledProcessError):
            subprocess.run(
                [sys.executable, "-m", "dramatist", *args, "--resume"],
                check=True,
                capture_output=True,
            )

    def test_legacy_resume(self):
        from dramatist.common.profiles import provenance

        current = provenance(CHARACTER, PARTNER)
        legacy = {
            "character_sha256": {
                k: current["character_sha256"][k] for k in ("graph.json", "style.md", "core.md")
            }
        }
        self.assertTrue(matches(legacy, current))
        self.assertFalse(matches(legacy, provenance(self.character, self.partner)))
        legacy["character_sha256"]["core.md"] = "changed"
        self.assertFalse(matches(legacy, current))
