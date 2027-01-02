"""Plan, generate and screen continuous One lives. All commands take a run directory."""

import argparse
import fcntl
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .collect import collect
from .filter import read_json
from .journal import initialize, load_codec, verify
from .publish import publish


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("plan", help="Freeze an independent population")
    init.add_argument("--population", choices=["qualification", "pilot"], default="qualification")
    init.add_argument("--seed", type=int, default=60704)
    init.add_argument(
        "--web", action="store_true", help="Allow live search and read-only page loads"
    )
    init.add_argument("--teacher-input-bytes", type=positive, default=300000)
    run = commands.add_parser("generate", help="Collect or resume until quota or pause")
    run.add_argument("--limit", type=positive, help="Maximum new decisions across all lives")
    run.add_argument(
        "--retry-invalid", action="store_true", help="Reopen exhausted decision attempts"
    )
    run.add_argument(
        "--extra-windows", type=positive, default=0, help="Increase each original depth by N"
    )
    screen = commands.add_parser("filter", help="Review and export to a new directory")
    screen.add_argument("--output", required=True, type=Path)
    screen.add_argument(
        "--verdicts", type=Path, help="Decision ID to keep/reject. Reject forks before that step"
    )
    for sub in (init, run, screen):
        sub.add_argument("folder", type=Path)
        if sub != init:
            sub.add_argument("--tokenizer", type=Path, help="Local pinned tokenizer.json")
    args = vars(parser.parse_args())
    command, folder = args.pop("command"), args.pop("folder")
    try:
        if command == "plan":
            plan = initialize(folder, **args)
            print(f"{len(plan['roots'])} lives, {sum(r['depth'] for r in plan['roots'])} windows")
            return
        with (
            (folder / "manifest.json").open() as lock,
            closing(
                sqlite3.connect((folder / "journal.db").resolve().as_uri() + "?mode=rw", uri=True)
            ) as db,
        ):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            plan = verify(folder, db)
            codec = load_codec(args.pop("tokenizer"), offline=command == "filter")
            if command == "generate":
                result = collect(folder, db, plan, codec, **args)
                print(json.dumps(result))
                if result["paused"]:
                    raise SystemExit(1)
            else:
                if args["verdicts"]:
                    args["verdicts"] = read_json(args["verdicts"])
                report = publish(db, plan, codec, **args)
                print(json.dumps({k: report[k] for k in ("counts", "splits")}))
    except (OSError, ValueError, RuntimeError, sqlite3.Error, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
