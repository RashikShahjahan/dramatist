"""Drive the simulator one JSON decision at a time, with no model or browser by default."""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path

from dramatist.common.profiles import ROOT, read_json
from dramatist.common.records import save
from dramatist.simulation.browsing import BrowserGym
from dramatist.simulation.episodic import Settings
from dramatist.simulation.exploration import Decision, Exploration, Trace

PROFILE = ROOT / "characters" / "one"


def instructions():
    return "\n\n".join((PROFILE / name).read_text().strip() for name in ("core.md", "style.md"))


def start(seed=60704):
    return Trace.start(Settings.model_validate(read_json(PROFILE / "settings.json")), seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Directory for trace.json")
    parser.add_argument("--web", action="store_true", help="Allow live read-only web requests")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int, default=60704)
    group.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    path = args.output / "trace.json"
    if args.resume:
        if not path.is_file():
            parser.error("No trace to resume")
        trace = Trace.model_validate_json(path.read_text())
    else:
        if path.exists():
            parser.error("Trace already exists. Use --resume or another directory.")
        trace = start(args.seed)
        args.output.mkdir(parents=True, exist_ok=True)
        save(path, trace.model_dump(mode="json", exclude_none=True))

    with ExitStack() as stack:
        browser = None

        def visit(url):
            nonlocal browser
            if browser is None:
                browser = BrowserGym()
                stack.callback(browser.close)
            return browser.visit(url)

        print(json.dumps(trace.visible(), ensure_ascii=False), flush=True)
        session = None
        for line in sys.stdin:
            try:
                decision = Decision.parse(line)
                if session is None:
                    session = Exploration(trace, visit=visit if args.web else None)
                session.step(decision)
            except ValueError as exc:
                parser.error(str(exc))
            save(path, session.trace.model_dump(mode="json", exclude_none=True))
            print(json.dumps(session.trace.visible(), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
