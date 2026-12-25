"""Serve the Zero playground and stream MLX, private Modal or OpenAI-compatible inference."""

import argparse
import json
import mimetypes
import os
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import httpx2 as httpx

from dramatist.chat import remote
from dramatist.chat.catalog import discover
from dramatist.chat.comparison import Checkpoint, local_updates, selection
from dramatist.cli.chat import STATIC, Handler

SITE = STATIC / "dist"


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
            selected = selection(request, catalog)
        except (TypeError, ValueError) as exc:
            return send({"error": str(exc)})

        if getattr(self.server, "modal_worker", None) is not None:
            import modal

            try:
                for update in self.server.modal_worker.remote_gen(request):
                    send(update)
            except ConnectionError:
                raise
            except (modal.Error, OSError, ValueError, RuntimeError, ImportError, TypeError):
                traceback.print_exc()
                send({"error": "Modal inference failed. Check the deployment and backend log."})
            return

        def run_remote(key):
            try:
                for reply in remote.stream(self.server.client, catalog[key].label, request, key):
                    send({key: reply})
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
                reason = str(exc) if type(exc) is ValueError else "Check the inference server."
                send({key: {"text": reason, "finish": "error"}})

        local = [key for key in selected if catalog[key].path]
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(run_remote, key) for key in selected if key not in local]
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
    parser.add_argument("--runs", type=Path, default=Path("runs"))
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
                from dramatist.chat.selected import APP
                from dramatist.chat.selected import catalog as selected_catalog

                catalog = selected_catalog()
                worker = modal.Function.from_name(APP, "generate")
            else:
                catalog = {} if args.api_only else discover(args.runs, args.checkpoint)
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
        server.labels = [
            entry.describe(name) if args.modal else entry.describe()
            for name, entry in catalog.items()
        ]
        print(f"Zero playground · http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
