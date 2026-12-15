"""Run the multi-turn control on local MLX against chat-completions endpoints."""

import asyncio
import json
import random

import httpx2 as httpx

from dramatist.common.endpoints import Endpoint as ChatEndpoint
from dramatist.common.endpoints import ROUTER
from dramatist.common.records import record_path, save

from .judge import parse_scores, score_schema, validate_scores
from .scenarios import Benchmark


class Endpoint(ChatEndpoint):
    async def complete(self, messages, turns=None):
        schema = None
        if turns and self.url == ROUTER and self.model == "qwen/qwen4-35b-a3b":
            schema = score_schema(turns)
            reminder = (
                f"Return exactly {turns} annotations, in order, with turn numbers 1 through {turns}."
            )
            system = {**messages[0], "content": f"{messages[0]['content']}\n\n{reminder}"}
            messages = [system, *messages[1:]]
        return await super().complete(
            messages,
            max_tokens=max(2048, 128 * turns) if turns else 512,
            parse_json=(lambda text: parse_scores(text, turns)) if turns else None,
            json_schema=schema,
        )


async def conversation(path, case, turns, seed, target, partner, judge, benchmark=None):
    benchmark = benchmark or Benchmark()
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
        user = await partner.complete(benchmark.partner_messages(case, history, turns))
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
                {"role": "system", "content": benchmark.rubric},
                {"role": "user", "content": json.dumps(history, ensure_ascii=False)},
            ],
            turns,
        )
        save(path, record)
    else:
        validate_scores(record["scores"], turns)
    return record


async def run(args, cases, benchmark):
    from dramatist.models.olmicro.inference import OlmicroChat

    async with httpx.AsyncClient(timeout=180) as client:
        partner = Endpoint(client, args.partner_url, args.partner, "partner")
        judge = Endpoint(client, args.judge_url, args.judge, "judge") if args.judge else None
        target = OlmicroChat(
            args.model,
            None if args.no_prompt else benchmark.system,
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
                path = record_path(args.output, case)
                result = await conversation(
                    path, case, args.turns, args.seed, target, partner, judge, benchmark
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
