"""Run the Zero multi-turn control on local MLX against chat-completions endpoints."""

import argparse
import asyncio
import json
import os
import random
from collections import Counter
from pathlib import Path

import httpx2 as httpx

import zero_benchmark as bench

ROUTER = "https://openrouter.ai/api/v1"
QWEN = "qwen/qwen3.6-27b"


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


class Endpoint:
    def __init__(self, client, url, model, role):
        self.client, self.url, self.model = client, url.rstrip("/"), model
        key_name = role.upper() + "_API_KEY"
        key = os.environ.get(key_name)
        if self.url == ROUTER:
            key = key or os.environ.get("OPENROUTER_API_KEY")
            if not key:
                raise ValueError(f"Set OPENROUTER_API_KEY or {key_name} for {model}")
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}

    async def complete(self, messages, turns=None):
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max(2048, 128 * turns) if turns else 512,
        }
        if self.url == ROUTER:
            body["reasoning"] = {"enabled": False}
        if turns:
            body["response_format"] = {"type": "json_object"}
        for attempt in range(3):
            try:
                response = await self.client.post(
                    self.url + "/chat/completions", headers=self.headers, json=body
                )
                response.raise_for_status()
                choice = response.json()["choices"][0]
                text = choice["message"]["content"]
                if (
                    choice.get("finish_reason") == "length"
                    or not isinstance(text, str)
                    or not text.strip()
                ):
                    raise ValueError(f"Empty or truncated output from {self.model}")
                if turns:
                    return bench.parse_scores(text, turns)
                if "<|im_start|>" in text or "<|im_end|>" in text:
                    raise ValueError("ChatML delimiter in partner message")
                return text.strip()
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in (408, 429) and exc.response.status_code < 500:
                    raise
                if attempt == 2:
                    raise
            except (httpx.TransportError, ValueError, KeyError, TypeError, IndexError):
                if attempt == 2:
                    raise
            await asyncio.sleep(2**attempt)


async def conversation(path, case, turns, seed, target, partner, judge):
    if path.exists():
        record = json.loads(path.read_text())
    else:
        record = {"case": case, "messages": [], "generation": []}
    history = record["messages"]
    if (
        record["case"] != case
        or len(history) != len(record["generation"]) * 2
        or len(history) > 2 * turns
        or ("scores" in record and len(history) != 2 * turns)
        or any(m["role"] != ("user", "assistant")[i % 2] for i, m in enumerate(history))
    ):
        raise ValueError(f"Inconsistent saved transcript in {path}")
    state = None
    for turn in range(len(history) // 2, turns):
        user = await partner.complete(bench.partner_messages(case, history, turns))
        history.append({"role": "user", "content": user})
        sample_seed = random.Random(f"{seed}/{case['id']}/{turn}").getrandbits(32)
        reply, state, stats = await target.reply(history, state, sample_seed)
        history.append({"role": "assistant", "content": reply})
        record["generation"].append(stats)
        save(path, record)
    del state
    if judge is None:
        return record
    if "scores" not in record:
        record["scores"] = await judge.complete(
            [
                {"role": "system", "content": bench.RUBRIC},
                {"role": "user", "content": json.dumps(history, ensure_ascii=False)},
            ],
            turns,
        )
        save(path, record)
    else:
        bench.validate_scores(record["scores"], turns)
    return record


async def run(args, cases):
    from inference import OlmicroChat

    async with httpx.AsyncClient(timeout=180) as client:
        partner = Endpoint(client, args.partner_url, args.partner, "partner")
        judge = Endpoint(client, args.judge_url, args.judge, "judge") if args.judge else None
        target = OlmicroChat(
            args.model,
            None if args.no_prompt else bench.SYSTEM,
            args.concurrency,
            args.max_tokens,
            args.temperature,
            args.presence_penalty,
        )
        slots = asyncio.Semaphore(args.concurrency)
        done = 0

        async def one(case):
            nonlocal done
            async with slots:
                path = args.output / f"conversation-{case['id']:04d}.json"
                result = await conversation(
                    path, case, args.turns, args.seed, target, partner, judge
                )
                done += 1
                print(f"{done}/{len(cases)} complete ({case['scenario']}, {path.name})", flush=True)
                return result

        try:
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(one(case)) for case in cases]
            return [task.result() for task in tasks]
        finally:
            target.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/eval/instruct"))
    parser.add_argument("--model", type=Path, help="Local Olmicro chat checkpoint")
    parser.add_argument("--no-prompt", action="store_true", help="For a merged Zero SFT model")
    parser.add_argument("--personas", type=Path, help="Local PersonaHub persona.jsonl")
    parser.add_argument("--development", action="store_true", help="Exclude reserved attacks")
    parser.add_argument("--conversations", type=int, default=250)
    parser.add_argument("--turns", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--presence-penalty", type=float, default=1.5)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--partner", default=QWEN)
    scoring = parser.add_mutually_exclusive_group()
    scoring.add_argument("--judge", default=QWEN)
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

    pool = bench.personas(args.personas, args.seed, args.development)
    cases = bench.draw(args.conversations, args.seed, pool, args.development)
    settings = {
        k: v
        for k, v in vars(args).items()
        if k not in {"plan_only", "output", "model", "personas", "resume", "concurrency"}
    }
    settings["model"] = (
        str(args.model.resolve())
        if args.model
        else f"{bench.INSTRUCT}@{bench.REVISION} (community)"
    )
    plan = {
        "settings": settings,
        "system": None if args.no_prompt else bench.SYSTEM,
        "partner_prompt": bench.PARTNER,
        "rubric": bench.RUBRIC if args.judge else None,
        "cases": cases,
    }
    manifest = args.output / "plan.json"
    if args.resume:
        if not manifest.exists() or json.loads(manifest.read_text()) != plan:
            parser.error("Cannot resume without a matching plan, settings and prompts")
    else:
        if args.output.exists():
            parser.error("Use a fresh --output or --resume a matching run")
        args.output.mkdir(parents=True)
        save(manifest, plan)
    print(dict(Counter(row["scenario"] for row in cases)))
    if args.plan_only:
        return
    results = asyncio.run(run(args, cases))
    if not args.judge:
        print(f"Saved {len(results)} unscored transcripts in {args.output}")
        return
    report = bench.summarize(results)
    save(args.output / "summary.json", report)
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
