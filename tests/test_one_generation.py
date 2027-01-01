import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from dramatist.simulation.exploration import Trace
from experiments.one.first_thoughts import sample
from experiments.one.generate import generate, sol
from experiments.one.run import main
from tests.test_one import PAGES, simulator


class TestGeneration(unittest.TestCase):
    def test_independent_starts_stop_before_browsing(self):
        answer = '{"thought":"What else?","action":{"op":"search","query":"what else"}}'
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("sys.stdout", io.StringIO()),
            patch("experiments.one.generate.sol", return_value=answer) as teacher,
            patch("dramatist.simulation.exploration.Exploration.step", side_effect=AssertionError),
        ):
            folder = Path(tmp)
            sample(folder, 3, 2)
            sample(folder, 3, 2)
            self.assertEqual(teacher.call_count, 3)
            prompts = {call.args[0] for call in teacher.call_args_list}
            self.assertEqual(len(prompts), 1)
            prompt, state = prompts.pop().split("State JSON\n")
            self.assertIn("no factual", prompt)
            self.assertEqual(json.loads(state), simulator().trace.visible())
            for index in range(1, 4):
                row = json.loads((folder / f"first-{index:03d}.json").read_text())
                self.assertEqual(row["decision"], json.loads(answer))
                self.assertEqual(row["state"], json.loads(state))

    def test_isolated_process(self):
        def run(args, **kwargs):
            self.assertIn("--ephemeral", args)
            self.assertIn('web_search="disabled"', args)
            self.assertIn("gpt-6.2-sol", args)
            self.assertNotIn("private", args)
            self.assertEqual(kwargs["input"], b"private")
            Path(args[args.index("--output-last-message") + 1]).write_text("answer")
            return Mock(returncode=0)

        with patch("subprocess.run", side_effect=run):
            self.assertEqual(sol("private"), "answer")

    def test_retry_before_navigation(self):
        visit = Mock(return_value=PAGES[0])
        session = simulator(visit=visit)
        answers = [
            "oops",
            '{"thought":"Bad.","action":{"op":"open","link":1}}',
            '{"thought":"What flies?","action":{"op":"search","query":"flight"}}',
            '{"thought":"I wonder."}',
        ]
        with patch("experiments.one.generate.sol", side_effect=answers) as teacher:
            generate(session, "test")
            visible = session.trace.visible()
            generate(session, "test")
        visit.assert_called_once()
        self.assertEqual(len(session.trace.events), 2)
        self.assertEqual(json.loads(teacher.call_args.args[0].split("State JSON\n")[1]), visible)
        self.assertNotIn("Bad.", teacher.call_args.args[0])

    def test_invalid_output_leaves_graph_untouched(self):
        session = simulator()
        before = session.trace
        with (
            patch("experiments.one.generate.sol", return_value="{}") as teacher,
            self.assertRaises(RuntimeError),
        ):
            generate(session, "test")
        self.assertIs(session.trace, before)
        self.assertEqual(teacher.call_count, 3)

    def test_twenty_steps_resume_and_branch(self):
        def drive(folder, *args):
            with patch("sys.argv", ["one", "--output", str(folder), *args]):
                main()
            return Trace.model_validate_json((folder / "trace.json").read_text())

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("sys.stdout", io.StringIO()),
            patch("sys.stderr", io.StringIO()),
            patch(
                "dramatist.simulation.exploration.Subconscious",
                return_value=simulator().subconscious,
            ),
            patch(
                "experiments.one.generate.sol", return_value='{"thought":"I wonder."}'
            ) as teacher,
        ):
            folder = Path(tmp)
            trace = drive(folder, "--steps", "20")
            self.assertEqual(len(trace.events), 20)
            first = teacher.call_args_list[0].args[0]
            self.assertEqual(
                json.loads(first.split("State JSON\n")[1]), simulator().trace.visible()
            )
            drive(folder, "--resume", "--steps", "20")
            self.assertEqual(teacher.call_count, 20)
            source = folder / "trace.json"
            saved = source.read_bytes()
            branch = drive(folder / "next", "--from-trace", str(source), "--steps", "21")
            self.assertEqual(branch.events[:-1], trace.events)
            self.assertEqual(source.read_bytes(), saved)
            self.assertEqual(drive(folder, "--resume", "--steps", "21"), branch)
            with self.assertRaises(SystemExit):
                drive(folder, "--resume", "--steps", "22", "--web")
