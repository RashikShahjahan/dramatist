"""Generate partner-led conversations with two independent teachers."""

import argparse
import asyncio
import json
from pathlib import Path

from dramatist.common.endpoints import ROUTER
from dramatist.common.profiles import profile_args, profiles
from dramatist.common.records import matches, save
from dramatist.data.export import export
from dramatist.data.generation import run
from dramatist.data.planning import SETTINGS, plan
from dramatist.simulation.character import Config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    profile_args(parser)
    parser.add_argument("--output", type=Path, default=Path("runs/generate"))
    parser.add_argument("--personas", type=Path, help="Local PersonaHub JSONL")
    parser.add_argument("--eval-seed", type=int, default=42, help="Reserve both evaluation pools")
    parser.add_argument("--seed", type=int, default=SETTINGS["seed"])
    parser.add_argument("--conversations", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--partner", help="Override the weighted partner model pool")
    parser.add_argument("--character-model", help="Override the weighted character model pool")
    parser.add_argument("--partner-url", default=ROUTER)
    parser.add_argument("--character-url", default=ROUTER)
    parser.add_argument("--keywords-only", action="store_true", help="Disable character embeddings")
    parser.add_argument("--character-config", type=Path, help="JSON simulator settings")
    parser.add_argument(
        "--plan-only", action="store_true", help="Preview draws without teacher calls"
    )
    parser.add_argument("--resume", action="store_true", help="Continue a matching plan")
    args = parser.parse_args()
    if min(args.conversations, args.concurrency) < 1:
        parser.error("Counts must be positive")
    try:
        config = Config.load(
            args.character_config, character=profiles(args)[0], keywords_only=args.keywords_only
        )
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    manifest = args.output / "plan.json"
    if not args.resume and args.output.exists():
        parser.error("Use a fresh --output or --resume a matching plan")
    spec = plan(args, config)
    if args.resume:
        if not manifest.exists() or not matches(json.loads(manifest.read_text()), spec):
            parser.error("Cannot resume without a matching plan, prompts and settings")
    else:
        args.output.mkdir(parents=True)
        save(manifest, spec)

    cases = spec["cases"]
    calls = sum(1 + 2 * case["exchanges"] for case in cases)
    print(f"{len(cases)} conversations, {calls} teacher calls for a fresh run before retries")
    if not args.plan_only:
        asyncio.run(run(args, cases, config))
        export(args.output, cases)
        print(f"Wrote {args.output / 'train.jsonl'}")


if __name__ == "__main__":
    main()
