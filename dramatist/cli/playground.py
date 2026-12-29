"""Serve the OpenZero playground and stream MLX, private Modal or OpenAI-compatible inference."""

import argparse
import json
import mimetypes
import os
import secrets
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import httpx2 as httpx

from dramatist.chat import remote
from dramatist.chat.catalog import Variant, discover
from dramatist.chat.comparison import Checkpoint, local_updates, messages, selection
from dramatist.chat.selected import APP, ORIGINAL_APP, ORIGINAL_ID
from dramatist.chat.selected import catalog as selected_catalog
from dramatist.cli.chat import STATIC, Handler

SITE = STATIC / "dist"


def lineup(runs, modal):
    """Keep the evaluation archive separate from the interactive selection."""
    entries = {}
    for key, spec in selected_catalog().items():
        if spec.stage != "sft":
            continue
        path = runs / Path(spec.path).relative_to("runs")
        if modal or (path / "model.safetensors").is_file():
            entries[key] = Variant(
                None if modal else path,
                "sft",
                spec.size.upper(),
                spec.detail,
                "Modal" if modal else "Local MLX",
            )
    entries[ORIGINAL_ID] = Variant(None, "original", "8B", "Moving Castles · BF16", "Modal")
    return entries


def subset(request, keys):
    """Send a worker only the prior messages for its own recipients."""
    turns = []
    for turn in request["turns"]:
        for key in keys:
            if key in turn["replies"]:
                turns.append(
                    {
                        "prompt": turn["prompt"],
                        "target": key,
                        "replies": {key: turn["replies"][key]},
                    }
                )
    return dict(request, models=keys, target="all", turns=turns)


def original_updates(request):
    import modal

    worker = modal.Cls.from_name(ORIGINAL_APP, "Zero")()
    lines = [msg["content"] for msg in messages(request, ORIGINAL_ID)]
    yield from worker.stream.remote_gen(
        lines,
        request["seed"],
        request["temperature"],
        request["presence_penalty"],
        request["max_tokens"],
    )


class Playground(Handler):
    def do_GET(self):
        route = urlsplit(self.path).path
        if route == "/models":
            return super().do_GET()
        if route == "/":
            file = SITE / "index.html"
        elif route.startswith("/assets/") and route == "/assets/" + Path(route).name:
            file = SITE / "assets" / Path(route).name
        else:
            return self.send_error(404)
        if not file.is_file():
            return self.send_error(404)
        self.respond(mimetypes.guess_type(file)[0] or "application/octet-stream", file.read_bytes())

    def stream(self, request):
        # Handler dispatches each comparison to the same single MLX worker.
        lock = threading.Lock()

        def send(event):
            with lock:
                self.wfile.write(json.dumps(event).encode() + b"\n")

        catalog = self.server.catalog
        try:
            selected = selection(request, catalog, limit=4)
            if request.get("seed") is None:
                request = dict(request, seed=secrets.randbits(32))
        except (TypeError, ValueError) as exc:
            return send({"error": str(exc)})

        def run_modal(keys, stream):
            pending = set(keys)
            try:
                for update in stream:
                    send(update)
                    pending.difference_update(k for k, v in update.items() if v["finish"])
            except ConnectionError:
                raise
            except Exception:  # noqa: BLE001 - remote workers may propagate arbitrary exceptions.
                traceback.print_exc()
            if pending:
                reason = "Modal inference failed. Check the deployment and backend log."
                send({k: {"text": reason, "finish": "error"} for k in pending})

        def run_remote(key):
            try:
                for reply in remote.stream(self.server.client, catalog[key].label, request, key):
                    send({key: reply})
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
                reason = str(exc) if type(exc) is ValueError else "Check the inference server."
                send({key: {"text": reason, "finish": "error"}})

        local = [key for key in selected if catalog[key].path]
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(run_remote, k) for k in selected if catalog[k].stage == "api"]
            if ORIGINAL_ID in selected:
                stream = ({ORIGINAL_ID: reply} for reply in original_updates(request))
                jobs.append(pool.submit(run_modal, [ORIGINAL_ID], stream))
            hosted = [k for k in selected if k != ORIGINAL_ID and catalog[k].source == "Modal"]
            if hosted:

                def hosted_updates():
                    yield from self.server.modal_worker.remote_gen(subset(request, hosted))

                jobs.append(pool.submit(run_modal, hosted, hosted_updates()))
            # Drop unused weights before allocating the new lineup.
            models = self.server.models
            for key in list(models):
                if key not in request["models"]:
                    del models[key]
            pending = set(local)
            try:
                for key in local:
                    if key not in models:
                        models[key] = Checkpoint(catalog[key].path)
                for update in local_updates(models, request, local):
                    send(update)
                    pending.difference_update(k for k, v in update.items() if v["finish"])
            except ConnectionError:
                raise
            except (OSError, ImportError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                traceback.print_exc()
                reason = str(exc) if isinstance(exc, ValueError) else "Check the MLX server log."
                send({k: {"text": reason, "finish": "error"} for k in pending})
            for job in jobs:
                job.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--runs", type=Path, help="Discover SFTs in a custom runs directory")
    parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    parser.add_argument(
        "--api-base", default=os.getenv("ZERO_API_BASE"), help="API URL including /v1"
    )
    parser.add_argument("--api-model", action="append", help="Model ID, repeat to skip discovery")
    parser.add_argument("--api-only", action="store_true", help="Do not register local checkpoints")
    parser.add_argument("--modal", action="store_true", help="Use the private Zero deployment only")
    args = parser.parse_args()
    if args.modal and (args.api_only or args.api_model or args.api_base or args.checkpoint):
        parser.error(
            "--modal serves only the pinned Zero catalog. Unset ZERO_API_BASE and omit API and checkpoint flags."
        )
    if not 0 <= args.port <= 65535:
        parser.error("Invalid port")
    if (args.api_model or args.api_only) and not args.api_base:
        parser.error("Set --api-base or ZERO_API_BASE")
    if not (SITE / "index.html").is_file():
        parser.error("Build the site with npm --prefix web ci && npm --prefix web run build")
    with ExitStack() as stack:
        client = worker = None
        try:
            if args.modal:
                try:
                    import modal
                except ImportError:
                    parser.error("Install modal==1.7.1 to use --modal")
                catalog = lineup(Path("runs"), modal=True)
                worker = modal.Function.from_name(APP, "generate")
            else:
                if args.api_only:
                    catalog = {}
                elif args.runs or args.checkpoint:
                    found = discover(args.runs or Path("runs"), args.checkpoint)
                    catalog = {k: v for k, v in found.items() if v.stage == "sft"}
                else:
                    catalog = lineup(Path("runs"), modal=False)
            if args.api_base:
                client = stack.enter_context(remote.connect(args.api_base))
                for entry in remote.variants(client, args.api_model):
                    catalog[entry.id] = entry
        except (OSError, ValueError, TypeError, KeyError, httpx.HTTPError) as exc:
            parser.error(f"Cannot register models ({exc}). Check paths or specify --api-model.")
        if not catalog:
            parser.error("No models found. Supply --checkpoint or --api-base.")
        server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", args.port), Playground))
        server.worker = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        server.catalog, server.models, server.client = catalog, {}, client
        server.modal_worker = worker
        server.labels = [entry.describe() | {"id": name} for name, entry in catalog.items()]
        print(f"OpenZero playground · http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
