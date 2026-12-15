"""Generate partner-led Zero conversations for SFT with two independent teachers."""

import argparse
import asyncio
import hashlib
import json
import random
import re
from dataclasses import asdict
from pathlib import Path

import httpx2 as httpx

import partner
from endpoints import ROUTER, Endpoint
from simulator import CHARACTER, CharacterSimulator, Config, State

# zero-prod-6k generation weights, mapped to OpenRouter model IDs.
PARTNER_MODELS = {
    "openai/gpt-5.4-nano": 3,
    "openai/gpt-oss-20b": 2.5,
    "qwen/qwen3-32b": 2,
    "openai/gpt-oss-120b": 2,
    "anthropic/claude-haiku-4.5": 0.5,
}
CHARACTER_MODELS = {
    "openai/gpt-5.4-mini": 3,
    "meta-llama/llama-3.1-8b-instruct": 2,
    "meta-llama/llama-3.3-70b-instruct": 2,
    "qwen/qwen3-32b": 2,
    "anthropic/claude-haiku-4.5": 0.5,
}
SAMPLING = {"temperature": 1.0, "max_tokens": 2048}


class Teacher(Endpoint):
    async def complete(self, messages):
        return await super().complete(messages, **SAMPLING)

    @staticmethod
    def validate(text):
        # The dataset card reports manual drops for these two partner failures.
        if "<|endoftext|>" in text or re.search(r"(?:[.?…]\s*){24,}", text):
            raise ValueError("End token or degenerate punctuation in teacher output")
        return Endpoint.validate(text)


def draw(index, seed, pool, partner_model=None, character_model=None):
    rng = random.Random(f"{seed}/{index}")

    def teacher(models):
        return rng.choices(list(models), weights=list(models.values()))[0]

    # Draw both even with overrides so changing one model never changes the other.
    partner_draw, character_draw = teacher(PARTNER_MODELS), teacher(CHARACTER_MODELS)
    return {
        "id": index,
        "partner_model": partner_model or partner_draw,
        "character_model": character_model or character_draw,
        "character_seed": rng.getrandbits(64),
        "exchanges": rng.randint(5, 20),
        **partner.sample(rng, pool),
    }


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def check_record(record, case):
    history = record["messages"]
    if (
        record["case"] != case
        or not record["goal"].strip()
        or len(history) > 2 * case["exchanges"]
        or record["state"]["turn"] != len(history) // 2
        or record["state"]["seed"] != case["character_seed"]
        or any(
            m["role"] != ("user", "assistant")[i % 2] or not m["content"].strip()
            for i, m in enumerate(history)
        )
    ):
        raise ValueError(f"Inconsistent saved conversation {case['id']}")
    Teacher.validate(record["goal"])
    for message in history:
        Teacher.validate(message["content"])


async def conversation(path, case, sim, partner_teacher, character_teacher):
    if path.exists():
        record = json.loads(path.read_text())
        check_record(record, case)
    else:
        goal = await partner_teacher.complete(partner.goal_messages(case))
        record = {
            "case": case,
            "goal": goal,
            "messages": [],
            "state": asdict(sim.initialize(case["character_seed"])),
        }
        save(path, record)

    speaker = partner.Partner.from_goal(case, record["goal"])
    history = record["messages"]
    while len(history) < 2 * case["exchanges"]:
        if len(history) % 2 == 0:
            text = await partner_teacher.complete(speaker.messages(history))
            history.append({"role": "user", "content": text})
            save(path, record)

        # State advances only when Zero's answer is safely paired with the input.
        turn = sim.step(State(**record["state"]), history[-1]["content"])
        reply = await character_teacher.complete(turn.messages(history))
        history.append({"role": "assistant", "content": reply})
        record["state"] = asdict(turn.state)
        save(path, record)


def record_path(output, case):
    return output / f"conversation-{case['id']:04d}.json"


def export(output, cases):
    path = output / "train.jsonl"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for case in cases:
            record = json.loads(record_path(output, case).read_text())
            check_record(record, case)
            if len(record["messages"]) != 2 * case["exchanges"]:
                raise ValueError(f"Incomplete conversation {case['id']}")
            f.write(json.dumps({"messages": record["messages"]}, ensure_ascii=False) + "\n")
    tmp.replace(path)


async def run(args, cases, config):
    sim = CharacterSimulator(config=config)
    slots = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=180) as client:

        async def one(case):
            async with slots:
                partner_teacher = Teacher(
                    client, args.partner_url, case["partner_model"], "partner"
                )
                character_teacher = Teacher(
                    client, args.character_url, case["character_model"], "character"
                )
                path = record_path(args.output, case)
                await conversation(path, case, sim, partner_teacher, character_teacher)
                print(f"Complete {path.name}", flush=True)

        async with asyncio.TaskGroup() as group:
            for case in cases:
                group.create_task(one(case))


def plan(args, config):
    pool = partner.training_pool(args.personas, args.seed, args.eval_seed)
    cases = [
        draw(i, args.seed, pool, args.partner, args.character_model)
        for i in range(args.conversations)
    ]
    return {
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "pool_size": len(pool),
        "partner_url": args.partner_url,
        "character_url": args.character_url,
        "sampling": SAMPLING,
        "prompts": [partner.ARTICULATE, partner.SYSTEM, partner.START, partner.BARE_START],
        "character_config": asdict(config),
        "character_sha256": {
            name: hashlib.sha256((CHARACTER / name).read_bytes()).hexdigest()
            for name in ("core.md", "style.md", "graph.json")
        },
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/generate"))
    parser.add_argument("--personas", type=Path, help="Local PersonaHub JSONL")
    parser.add_argument("--eval-seed", type=int, default=42, help="Reserve both evaluation pools")
    parser.add_argument("--seed", type=int, default=60704)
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
        config = Config.load(args.character_config, keywords_only=args.keywords_only)
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    manifest = args.output / "plan.json"
    if not args.resume and args.output.exists():
        parser.error("Use a fresh --output or --resume a matching plan")
    spec = plan(args, config)
    if args.resume:
        if not manifest.exists() or json.loads(manifest.read_text()) != spec:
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
