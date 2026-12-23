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
from dramatist.cli.playground import Playground, selection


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
