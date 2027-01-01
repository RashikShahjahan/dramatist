import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from dramatist.chat.catalog import discover
from dramatist.chat.torch_inference import generate_updates
from dramatist.chat.zero import EXPORTS
from dramatist.chat.zero_weights import link_local, resolve
from dramatist.cli.playground import Playground, lineup

IDS = ["zero-275m-rl", "zero-450m-rl", "zero-810m-inkling-rl"]


def request(**options):
    return {
        "models": IDS,
        "prompt": "Who are you?",
        "temperature": 0.7,
        "presence_penalty": 1.5,
        "max_tokens": 32,
        "seed": 0,
        "turns": [],
    } | options


class ModalInferenceTests(unittest.TestCase):
    @patch("dramatist.chat.torch_inference.TorchCheckpoint")
    def test_load_only_selected_and_keep_weights_warm(self, load):
        models = {}
        root = Path("/weights")
        load.return_value.reply.side_effect = lambda *_: iter([{"text": "Zero", "finish": "stop"}])
        for _ in range(2):
            events = list(generate_updates(request(target=IDS[2]), root, models))
            self.assertEqual(events, [{IDS[2]: {"text": "Zero", "finish": "stop"}}])
        load.assert_called_once_with(root / IDS[2], EXPORTS[IDS[2]])
        self.assertEqual(load.return_value.reply.call_args.args[1], 0)
        events = list(generate_updates(request(), root, models))
        self.assertEqual(list(events[0]), IDS)
        self.assertEqual(load.call_count, 3)
        with self.assertRaises(ValueError):
            list(generate_updates(request(models=["../private"]), root, models))
        self.assertEqual(load.call_count, 3)

    def test_playground_streams_one_private_call_for_the_whole_comparison(self):
        catalog = lineup(Path("runs"), modal=True)
        hosted = [key for key, entry in catalog.items() if entry.stage == "sft"]
        self.assertEqual(len(hosted), 3)
        worker = Mock()
        event = {key: {"text": "Zero", "finish": "stop"} for key in hosted}
        worker.remote_gen.return_value = iter([event])
        handler = Playground.__new__(Playground)
        handler.wfile = io.BytesIO()
        handler.server = SimpleNamespace(catalog=catalog, models={}, modal_worker=worker)
        handler.stream(request(models=hosted))
        handler.stream(request(models=hosted, seed=-1))
        worker.remote_gen.assert_called_once_with(request(models=hosted, target="all"))
        good, bad = map(json.loads, handler.wfile.getvalue().splitlines())
        self.assertEqual(good, event)
        self.assertIn("error", bad)

    def test_catalog_is_unique_and_browser_safe(self):
        self.assertEqual(len(EXPORTS), 7)
        self.assertEqual(len({s.sha256 for s in EXPORTS.values()}), 7)
        for name, spec in EXPORTS.items():
            view = spec.describe(name)
            self.assertEqual(view["id"], name)
            self.assertEqual(view["source"], "Modal")
            self.assertNotIn("path", view)
            self.assertEqual(len(bytes.fromhex(spec.sha256)), 32)
            self.assertEqual(len(spec.revision), 40 if name != IDS[-1] else 0)

    @patch("dramatist.chat.catalog.cached_bases", return_value=[])
    def test_local_alternative_matches_the_private_catalog(self, _):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {}
            for name, spec in EXPORTS.items():
                for file in spec.hashes():
                    source = root / (name + file)
                    source.write_text('{"model_type":"olmicro"}')
                    files[f"/{name}/{file}"] = source
            link_local(files, root / "linked")
            catalog = discover(root / "linked", [])
            self.assertEqual(len(catalog), 7)
            self.assertEqual(sorted(m.stage for m in catalog.values()), ["rl"] * 3 + ["sft"] * 4)
            with self.assertRaises(FileExistsError):
                link_local(files, root / "linked")

    @patch("huggingface_hub.hf_hub_download")
    def test_inventory_offline_and_upload_checks_before_transfer(self, download):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "model.safetensors"
            checkpoint.write_bytes(b"test")
            spec = Mock(path="missing", revision="locked", prefix="sft/", size="275m")
            spec.hashes.return_value = {checkpoint.name: hashlib.sha256(b"test").hexdigest()}
            download.return_value = str(checkpoint)
            with patch.dict(EXPORTS, {"test": spec}, clear=True):
                self.assertEqual(resolve(root), {})
                download.assert_not_called()
                self.assertEqual(
                    resolve(root, download=True), {"/test/model.safetensors": checkpoint}
                )
                download.assert_called_once_with(
                    "Rashik24/dramatist-zero-275m",
                    "sft/model.safetensors",
                    revision="locked",
                    token=True,
                )
                checkpoint.write_bytes(b"incorrect")
                with self.assertRaisesRegex(ValueError, "Unexpected"):
                    resolve(root, download=True)
