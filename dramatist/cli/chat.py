"""Chat with Base, SFT and RL side by side on this Mac."""

import argparse
import json
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dramatist.chat.comparison import Checkpoint, compare
from dramatist.common.profiles import config

STATIC = Path(__file__).resolve().parents[1] / "chat"
FILES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/art.js": ("art.js", "text/javascript"),
}
ZERO = config("rl/zero-lock")
SFT = Path(ZERO["sft"])
RL = Path(ZERO["checkpoint"])
# The browser keys saved conversations by these labels. Preserve earlier pairs.
LABELS = {
    SFT: "Zero repaired · Epoch 1",
    RL: "Zero Custom400 · Step 300",
    Path("runs/zero-repaired-rl-300/step-300"): "Zero repaired · Step 300",
    Path("runs/zero-rebuild-sft/epoch-1"): "Zero · Epoch 1",
    Path("runs/zero-rebuild-rl-300/step-300"): "Zero · Step 300",
}


def checkpoint_label(path):
    return LABELS.get(path, "/".join(path.parts[-2:]))


class Handler(BaseHTTPRequestHandler):
    def respond(self, mime, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        if data is not None:
            self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if data is not None:
            self.wfile.write(data)

    def do_GET(self):
        if self.path == "/models":
            self.respond("application/json", json.dumps(self.server.labels).encode())
        elif self.path in FILES:
            name, mime = FILES[self.path]
            self.respond(mime, (STATIC / name).read_bytes())
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/chat":
            return self.send_error(404)
        hosts = {f"{host}:{self.server.server_port}" for host in ("127.0.0.1", "localhost")}
        host = self.headers.get("Host")
        if host not in hosts or self.headers.get("Origin") not in (None, f"http://{host}"):
            return self.send_error(403)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2**20:
                raise ValueError("Invalid request size")
            request = json.loads(self.rfile.read(size))
        except (ValueError, RecursionError):
            return self.respond("text/plain", b"Invalid or oversized conversation", 400)
        self.respond("application/x-ndjson", None)
        try:
            self.server.worker.submit(self.stream, request).result()
        except ConnectionError:
            pass  # Closing the fetch stream stops decoding all three models.

    def stream(self, request):
        def send(event):
            self.wfile.write(json.dumps(event).encode() + b"\n")

        try:
            for update in compare(self.server.models, request):
                send(update)
        except (TypeError, ValueError) as exc:
            send({"error": str(exc)})
        except RuntimeError:
            traceback.print_exc()
            send({"error": "Generation failed. See the server log for details."})


def base_checkpoint():
    from huggingface_hub import snapshot_download

    from dramatist.training.trainer import BASE, REVISION

    return Path(
        snapshot_download(
            BASE,
            revision=REVISION,
            local_files_only=True,
            allow_patterns=["config.json", "model.safetensors", "tokenizer.json"],
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Override the cached Olmicro 275M Base")
    parser.add_argument("--sft", type=Path, default=SFT, help=f"SFT folder (default {SFT})")
    parser.add_argument("--rl", type=Path, default=RL, help=f"Merged RL folder (default {RL})")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("Invalid port")
    try:
        paths = {"base": args.base or base_checkpoint(), "sft": args.sft, "rl": args.rl}
    except FileNotFoundError:
        parser.error("Olmicro 275M Base is not cached. Set --base to a local checkpoint.")
    for name, path in paths.items():
        for file in ("config.json", "model.safetensors", "tokenizer.json"):
            if not (path / file).is_file():
                parser.error(f"Missing {path / file}. Set --{name} to a local Olmicro checkpoint.")

    with (
        ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server,
        ThreadPoolExecutor(max_workers=1) as worker,
    ):
        server.worker = worker
        server.labels = {
            "base": args.base.name if args.base else "Olmicro 275M",
            "sft": checkpoint_label(args.sft),
            "rl": checkpoint_label(args.rl),
        }
        print("Loading local checkpoints…", flush=True)
        server.models = {k: worker.submit(Checkpoint, path).result() for k, path in paths.items()}
        print(f"Dramatist is ready at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
