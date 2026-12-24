"""Offline checks for single-worker Modal recovery."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.modal.reinforce import check_resume


class TestRecovery(unittest.TestCase):
    def test_requires_matching_unfinished_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            vault = Path(folder)
            (vault / "plan.json").write_text("{}")
            (vault / "progress.json").write_text(json.dumps({"step": 19}))
            with self.assertRaisesRegex(ValueError, "optimizer state"):
                check_resume(vault, 19)
            (vault / "latest.safetensors").touch()
            check_resume(vault, 19)
            with self.assertRaisesRegex(ValueError, "Progress changed"):
                check_resume(vault, 18)
            (vault / "complete.json").touch()
            with self.assertRaisesRegex(ValueError, "unfinished"):
                check_resume(vault, 19)
