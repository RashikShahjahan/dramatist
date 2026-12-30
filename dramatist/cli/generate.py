"""Generate episodes with a character teacher and a persona or environment Partner."""

import argparse
import asyncio
import json
from pathlib import Path

from dramatist.common.endpoints import ROUTER
from dramatist.common.profiles import DEFAULTS, profile_args, read_json, resolve
from dramatist.common.records import matches, save
from dramatist.data.export import export
from dramatist.data.generation import run
from dramatist.data.planning import SETTINGS, plan
from dramatist.simulation.character import Config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    profile_args(parser)
    parser.set_defaults(partner_profile=None)
    parser.add_argument("--output", type=Path, default=Path("runs/generate"))
    parser.add_argument("--personas", type=Path, help="Local PersonaHub JSONL")
    parser.add_argument("--eval-seed", type=int, default=42, help="Reserve both evaluation pools")
    parser.add_argument("--seed", type=int, default=SETTINGS["seed"])
    parser.add_argument("--conversations", "--episodes", type=int, default=1)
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
    manifest = args.output / "plan.json"
    if not args.resume and args.output.exists():
        parser.error("Use a fresh --output or --resume a matching plan")
    try:
        character = resolve("characters", args.character)
        if args.partner_profile is None:
            metadata = character / "character.json"
            profile = read_json(metadata) if metadata.exists() else {}
            args.partner_profile = profile.get("partner", DEFAULTS["partner"])
        config = Config.load(
            args.character_config, character=character, keywords_only=args.keywords_only
        )
        spec = plan(args, config)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    if args.resume:
        if not manifest.exists() or not matches(json.loads(manifest.read_text()), spec):
            parser.error("Cannot resume without a matching plan, prompts and settings")
    else:
        args.output.mkdir(parents=True)
        save(manifest, spec)

    cases = spec["cases"]
    turns = sum(case["exchanges"] for case in cases)
    if "harness" in spec or cases[0].get("partner_type") == "environment":
        print(f"{len(cases)} episodes, up to {turns} turns. Teacher calls vary by episode.")
    else:
        print(f"{len(cases)} conversations, {len(cases) + 2 * turns} teacher calls before retries")
    if not args.plan_only:
        asyncio.run(run(args, cases, config))
        export(args.output, cases)
        print(f"Wrote {args.output / 'train.jsonl'}")


if __name__ == "__main__":
    main()
