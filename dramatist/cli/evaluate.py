"""Evaluate a local chat model against a character profile."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from dramatist.common.endpoints import ROUTER
from dramatist.common.profiles import profile_args, profiles, provenance
from dramatist.common.records import matches, save
from dramatist.evaluation.harness import run
from dramatist.evaluation.metrics import summarize
from dramatist.evaluation.scenarios import INSTRUCT, REVISION, SETTINGS, Benchmark, personas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    profile_args(parser)
    parser.add_argument("--output", type=Path, default=Path("runs/eval/instruct"))
    parser.add_argument("--model", type=Path, help="Local Olmicro chat checkpoint")
    parser.add_argument("--no-prompt", action="store_true", help="For a merged SFT model")
    parser.add_argument("--personas", type=Path, help="Local PersonaHub persona.jsonl")
    parser.add_argument("--development", action="store_true", help="Exclude reserved attacks")
    parser.add_argument("--conversations", type=int, default=SETTINGS["conversations"])
    parser.add_argument("--turns", type=int, default=SETTINGS["turns"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--presence-penalty", type=float, default=1.5)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--partner", default=SETTINGS["partner"])
    scoring = parser.add_mutually_exclusive_group()
    scoring.add_argument("--judge", default=SETTINGS["judge"])
    scoring.add_argument(
        "--no-judge",
        dest="judge",
        action="store_const",
        const=None,
        help="Save transcripts without calling a judge",
    )
    for role in ("partner", "judge"):
        parser.add_argument(f"--{role}-url", default=ROUTER, help="Chat API base URL including /v1")
    parser.add_argument("--plan-only", action="store_true", help="Save cases without model calls")
    parser.add_argument("--resume", action="store_true", help="Continue a matching run")
    args = parser.parse_args()
    if min(args.conversations, args.turns, args.max_tokens, args.concurrency) < 1:
        parser.error("Counts must be positive")
    if not 0 <= args.temperature <= 2 or not -2 <= args.presence_penalty <= 2:
        parser.error("Expected temperature in [0,2] and presence penalty in [-2,2]")
    if args.no_prompt and not args.model:
        parser.error("--no-prompt requires a local checkpoint")

    character, partner = profiles(args)
    bench = Benchmark(character, partner)
    pool = personas(args.personas, args.seed, args.development)
    cases = bench.draw(args.conversations, args.seed, pool, args.development)
    settings = {
        k: v
        for k, v in vars(args).items()
        if k
        not in {
            "character",
            "partner_profile",
            "plan_only",
            "output",
            "model",
            "personas",
            "resume",
            "concurrency",
        }
    }
    settings["model"] = (
        str(args.model.resolve()) if args.model else f"{INSTRUCT}@{REVISION} (community)"
    )
    plan = {
        **provenance(character, partner),
        "settings": settings,
        "system": None if args.no_prompt else bench.system,
        "partner_prompt": bench.partner,
        "rubric": bench.rubric if args.judge else None,
        "cases": cases,
    }
    manifest = args.output / "plan.json"
    if args.resume:
        if not manifest.exists() or not matches(json.loads(manifest.read_text()), plan):
            parser.error("Cannot resume without a matching plan, settings and prompts")
    else:
        if args.output.exists():
            parser.error("Use a fresh --output or --resume a matching run")
        args.output.mkdir(parents=True)
        save(manifest, plan)
    print(dict(Counter(row["scenario"] for row in cases)))
    if args.plan_only:
        return
    results = asyncio.run(run(args, cases, bench))
    if not args.judge:
        print(f"Saved {len(results)} unscored transcripts in {args.output}")
        return
    report = summarize(results, character)
    save(args.output / "summary.json", report)
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
