import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx2 as httpx

from dramatist.chat import remote
from dramatist.chat.catalog import Variant, discover
from dramatist.chat.selected import ORIGINAL_ID
from dramatist.cli.playground import Playground, lineup, selection, subset


def payload(**overrides):
    return {
        "models": ["local", "remote"],
        "prompt": "And now?",
        "turns": [
            {"prompt": "Hello", "replies": {"local": "Left", "remote": "Right"}},
            {"prompt": "Private", "target": "local", "replies": {"local": "Only left"}},
        ],
        "temperature": 0.7,
        "presence_penalty": 1.5,
        "max_tokens": 64,
        "seed": 0,
    } | overrides


class PlaygroundTests(unittest.TestCase):
    @patch("dramatist.chat.catalog.cached_bases", return_value=[])
    def test_discovers_nested_exports_skipping_archived_weights(self, _):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ["zero-810m-inkling/rl/step-300", "zero-sft/epoch-1", "other"]:
                path = root / name
                path.mkdir(parents=True)
                (path / "config.json").write_text('{"model_type":"olmicro","hidden_size":1024}')
                (path / "tokenizer.json").touch()
                if "sft" not in name:
                    (path / "model.safetensors").touch()
            catalog = discover(root, [])
            self.assertEqual(len(catalog), 1)
            item = next(iter(catalog.values()))
            self.assertEqual((item.stage, item.size), ("rl", "810M"))
            self.assertNotIn(folder, json.dumps(item.describe()))
            self.assertIn(item.id, discover(root, [item.path]))
            with self.assertRaisesRegex(ValueError, "Missing"):
                discover(root, [root / "zero-sft/epoch-1"])

    def test_interactive_catalog_excludes_training_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for size in ("275m", "450m", "810m"):
                path = root / "zero-three-size-lora" / size / "epoch-3"
                path.mkdir(parents=True)
                (path / "model.safetensors").touch()
            for hosted in (False, True):
                models = lineup(root, hosted)
                self.assertEqual(
                    list(models),
                    [
                        "zero-275m-sft-e3",
                        "zero-450m-sft-e3",
                        "zero-810m-sft-e3",
                        ORIGINAL_ID,
                    ],
                )
                self.assertEqual(models[ORIGINAL_ID].stage, "original")
                for key, entry in models.items():
                    self.assertEqual(entry.path is None, hosted or key == ORIGINAL_ID)
                with self.assertRaises(ValueError):
                    selection(payload(models=["zero-275m-rl-190"], turns=[]), models, limit=4)

    @patch("dramatist.cli.playground.original_updates")
    def test_four_streams_separate_histories_and_targeting(self, original):
        handler = Playground.__new__(Playground)
        handler.wfile = io.BytesIO()
        models = lineup(Path("runs"), True)
        keys = list(models)
        worker = Mock()
        worker.remote_gen.return_value = iter(
            [{k: {"text": k, "finish": "stop"} for k in keys[:3]}]
        )
        handler.server = SimpleNamespace(catalog=models, models={}, modal_worker=worker)
        request = payload(
            models=keys,
            turns=[
                {"prompt": "All", "replies": {k: k for k in keys}},
                {"prompt": "Private", "target": ORIGINAL_ID, "replies": {ORIGINAL_ID: "Secret"}},
            ],
        )
        original.return_value = iter([{"text": "Eight", "finish": "stop"}])
        handler.stream(request)
        events = [json.loads(x) for x in handler.wfile.getvalue().splitlines()]
        self.assertEqual({key for e in events for key in e}, set(keys))
        reduced = worker.remote_gen.call_args.args[0]
        self.assertEqual(selection(reduced, models), keys[:3])
        self.assertNotIn("Secret", json.dumps(reduced))
        self.assertNotIn(ORIGINAL_ID, json.dumps(reduced))
        worker.reset_mock()
        original.reset_mock()
        handler.stream(dict(request, target=keys[0]))
        original.assert_not_called()
        worker.remote_gen.assert_called_once_with(subset(request, keys[:1]))

    def test_original_only_sends_its_own_messages(self):
        import sys

        from dramatist.cli.playground import original_updates

        sdk = Mock()
        stream = sdk.Cls.from_name.return_value.return_value.stream.remote_gen
        stream.return_value = iter([{"text": "Test", "finish": "stop"}])
        request = payload(
            models=["local", ORIGINAL_ID],
            turns=[
                {"prompt": "All", "replies": {"local": "Local", ORIGINAL_ID: "Original"}},
                {"prompt": "Private", "target": "local", "replies": {"local": "Secret"}},
            ],
        )
        with patch.dict(sys.modules, modal=sdk):
            self.assertEqual(next(iter(original_updates(request)))["text"], "Test")
        stream.assert_called_once_with(["All", "Original", "And now?"], 0, 0.7, 1.5, 64)

    def test_only_unique_catalog_ids_allowed(self):
        catalog = {"local", "remote", "third", "fourth"}
        for ids in ([], ["remote", "remote"], ["/tmp/model"], list(catalog), [None], "local"):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                selection(payload(models=ids, turns=[]), catalog)
        for bad in ({"target": "third"}, {"seed": -1}, {"seed": True}, {"seed": 2**32}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                selection(payload(**bad), catalog)
        self.assertEqual(selection(payload(target="local"), catalog), ("local",))

    def test_remote_catalog_and_mixed_stream(self):
        calls = []

        def api(request):
            calls.append(request)
            if request.method == "GET":
                return httpx.Response(200, json={"data": [{"id": "zero-test"}]})
            return httpx.Response(
                200,
                text=': heartbeat\n\ndata: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"!"},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n",
            )

        with httpx.Client(
            base_url="https://example.test/v1/", transport=httpx.MockTransport(api)
        ) as client:
            (model,) = remote.variants(client, None)
            self.assertEqual(model.label, "zero-test")
            handler = Playground.__new__(Playground)
            handler.wfile = io.BytesIO()
            checkpoint = Mock()
            checkpoint.reply.return_value = iter([{"text": "Local", "finish": "stop"}])
            handler.server = SimpleNamespace(
                catalog={"local": Variant(Path("test"), "sft", "810M", "Test"), "remote": model},
                models={"local": checkpoint, "unused": Mock()},
                client=client,
            )
            handler.stream(payload())
            self.assertEqual(list(handler.server.models), ["local"])
            self.assertEqual(checkpoint.reply.call_args.args[1], 0)
            self.assertNotIn("Right", checkpoint.reply.call_args.args[0])
            events = [json.loads(line) for line in handler.wfile.getvalue().splitlines()]
            self.assertEqual([e["remote"]["text"] for e in events if "remote" in e], ["Hi", "Hi!"])
            self.assertEqual([e["local"]["text"] for e in events if "local" in e], ["Local"])
            self.assertEqual([r.url.path for r in calls], ["/v1/models", "/v1/chat/completions"])
            body = json.loads(calls[1].content)
            self.assertEqual(body["seed"], 0)
            self.assertEqual(body["model"], "zero-test")
            self.assertEqual(
                [m["content"] for m in body["messages"]], ["Hello", "Right", "And now?"]
            )

    def test_server_credentials_and_explicit_ids(self):
        with (
            patch.dict(os.environ, ZERO_API_KEY="test-only"),
            remote.connect("https://example.test/v1") as client,
        ):
            (model,) = remote.variants(client, ["zero"])
            self.assertNotIn("test-only", json.dumps(model.describe()))
            self.assertEqual(client.headers["authorization"], "Bearer test-only")
        for url in [
            "file:///tmp/",
            "https://key@example.test/v1",
            "https://example.test/v1?key=private",
        ]:
            with self.assertRaises(ValueError):
                remote.connect(url)

    def test_interrupted_remote_stream_and_server_error(self):
        for status in (200, 401):

            def api(request, status=status):
                return httpx.Response(status, text="private diagnostic")

            with httpx.Client(
                base_url="http://test/", transport=httpx.MockTransport(api)
            ) as client:
                with self.assertRaises(ValueError) as raised:
                    list(remote.stream(client, "test", payload(), "remote"))
                self.assertNotIn("private diagnostic", str(raised.exception))
