"""Generate a trajectory with Sol or read manual decisions with --stdin."""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path

from dramatist.common.profiles import ROOT, read_json
from dramatist.common.records import save
from dramatist.simulation.browsing import SEARCH_URL, BrowserGym, SearchUnavailable
from dramatist.simulation.episodic import Settings
from dramatist.simulation.exploration import Decision, Exploration, Trace

from .generate import generate, prepare
from .search import search

DEFAULT_STEPS = 50
PROFILE = ROOT / "characters" / "one"


def instructions():
    return "\n\n".join(
        (PROFILE / name).read_text().strip() for name in ("teacher.md", "core.md", "style.md")
    )


def start(seed=60704):
    return Trace.start(Settings.model_validate(read_json(PROFILE / "settings.json")), seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Directory for trace.json")
    parser.add_argument("--web", action="store_true", help="Allow live read-only web requests")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help="Generate with Sol until this total event count (default: %(default)s)",
    )
    mode.add_argument("--stdin", action="store_true", help="Read decisions from stdin until EOF")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int, default=60704)
    group.add_argument("--resume", action="store_true")
    group.add_argument("--from-trace", type=Path, help="Branch from a saved trace.json")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    path = args.output / "trace.json"
    if args.resume:
        if not path.is_file():
            parser.error("No trace to resume")
        trace = Trace.model_validate_json(path.read_text())
        if trace.version == 1:
            parser.error("Use --from-trace with a new output directory to continue a v1 trace.")
        trace = trace.branch()
    else:
        if path.exists():
            parser.error("Trace already exists. Use --resume or another directory.")
        if args.from_trace:
            trace = Trace.model_validate_json(args.from_trace.read_text()).branch()
        else:
            trace = start(args.seed)
        args.output.mkdir(parents=True, exist_ok=True)
        save(path, trace.model_dump(mode="json", exclude_none=True))

    with ExitStack() as stack:
        browser = None

        def visit(url):
            nonlocal browser
            if url.startswith(SEARCH_URL + "?"):
                step = len(session.trace.events) + 1
                return search(url, args.output / "searches" / f"{step:03d}.json")
            if browser is None:
                browser = BrowserGym()
                stack.callback(browser.close)
            return browser.visit(url)

        if not args.stdin:
            if len(trace.events) >= args.steps:
                print(f"Already at step {len(trace.events)}.", file=sys.stderr)
                return
            try:
                prompt = prepare(args.output, instructions(), args.web)
                session = Exploration(trace, visit=visit if args.web else None)
                while len(session.trace.events) < args.steps:
                    event = generate(session, prompt)
                    save(path, session.trace.model_dump(mode="json", exclude_none=True))
                    print(
                        event.model_dump_json(
                            exclude_none=True, exclude={"result": {"document", "source"}}
                        ),
                        flush=True,
                    )
            except (OSError, RuntimeError, ValueError) as exc:
                parser.error(str(exc))
            return

        print(json.dumps(trace.visible(), ensure_ascii=False), flush=True)
        session = None
        for line in sys.stdin:
            try:
                decision = Decision.parse(line)
                if session is None:
                    session = Exploration(trace, visit=visit if args.web else None)
                session.step(decision)
            except (ValueError, SearchUnavailable) as exc:
                parser.error(str(exc))
            save(path, session.trace.model_dump(mode="json", exclude_none=True))
            print(json.dumps(session.trace.visible(), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
