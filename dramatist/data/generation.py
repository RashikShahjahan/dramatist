import asyncio
import json
import re
from dataclasses import asdict

import httpx2 as httpx

from dramatist.common.endpoints import MISTRAL_5, ROUTER, Endpoint
from dramatist.common.profiles import profiles
from dramatist.common.records import record_path, save
from dramatist.simulation import partner
from dramatist.simulation.character import CharacterSimulator, State

from .planning import SAMPLING


class Teacher(Endpoint):
    async def complete(self, messages):
        if self.url == ROUTER and self.model in MISTRAL_5:
            # Reasoning shares the completion budget with the visible reply.
            return await super().complete(messages, **SAMPLING, retry_max_tokens=8192)
        return await super().complete(messages, **SAMPLING)

    @staticmethod
    def validate(text):
        # The dataset card reports manual drops for these two partner failures.
        if "<|endoftext|>" in text or re.search(r"(?:[.?…]\s*){24,}", text):
            raise ValueError("End token or degenerate punctuation in teacher output")
        return Endpoint.validate(text)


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


async def conversation(
    path, case, sim, partner_teacher, character_teacher, profile=partner.DEFAULT
):
    if path.exists():
        record = json.loads(path.read_text())
        check_record(record, case)
    else:
        goal = await partner_teacher.complete(partner.goal_messages(case, profile))
        record = {
            "case": case,
            "goal": goal,
            "messages": [],
            "state": asdict(sim.initialize(case["character_seed"])),
        }
        save(path, record)

    speaker = partner.Partner.from_goal(case, record["goal"], profile)
    history = record["messages"]
    while len(history) < 2 * case["exchanges"]:
        if len(history) % 2 == 0:
            text = await partner_teacher.complete(speaker.messages(history))
            history.append({"role": "user", "content": text})
            save(path, record)

        # State advances only when the character's answer is safely paired with the input.
        turn = sim.step(State(**record["state"]), history[-1]["content"])
        reply = await character_teacher.complete(turn.messages(history))
        history.append({"role": "assistant", "content": reply})
        record["state"] = asdict(turn.state)
        save(path, record)


async def run(args, cases, config):
    character, folder = profiles(args)
    profile = partner.Profile(folder)
    sim = CharacterSimulator(character, config=config)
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
                await conversation(path, case, sim, partner_teacher, character_teacher, profile)
                print(f"Complete {path.name}", flush=True)

        async with asyncio.TaskGroup() as group:
            for case in cases:
                group.create_task(one(case))
