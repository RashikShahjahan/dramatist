"""Run a bounded One performance campaign. Codex proposes changes to candidate.py."""

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

from . import campaign


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="job", required=True)
    for name, description in (
        ("init", "Freeze the evaluator and create a candidate in a new directory"),
        ("status", "Show the leader, deadline, free space and trial ledger"),
        ("check", "Compare independent small-model probes"),
        ("profile", "Compare a pinned 275M block with the current leader"),
        ("screen", "Compare two 64K updates per arm, including warmup"),
        ("confirm", "Run ABBA with four updates, validation and reload per arm"),
    ):
        sub = commands.add_parser(name, help=description)
        sub.add_argument("folder", type=Path)
        if name == "init":
            sub.add_argument("--minutes", type=int, required=True)
        elif name != "status":
            sub.add_argument("--hypothesis", required=True)
            sub.add_argument("--prediction", required=True)
        if name == "profile":
            sub.add_argument("--kind", choices=["attention", "delta"], required=True)
            sub.add_argument(
                "--length", type=int, choices=[512, 2048, 8192, 16384, 65536], default=2048
            )
    args = parser.parse_args(argv)
    folder = args.folder.resolve()
    try:
        if args.job == "init":
            campaign.init(folder, args.minutes)
        if args.job in ("init", "status"):
            records = campaign.history(folder)
            plan = campaign.read(folder / "plan.json")
            result = {
                "candidate": str(folder / "candidate.py"),
                "leader": str(campaign.leader(folder, records)),
                "remaining_seconds": max(0, int(plan["deadline"] - time.time())),
                "free_gib": round(shutil.disk_usage(folder).free / campaign.GIB, 2),
                "records": records,
            }
        else:
            result = campaign.run(folder, args)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
