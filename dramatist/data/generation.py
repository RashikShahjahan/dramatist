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
from dramatist.simulation.environment import Environment
from dramatist.simulation.extensions import entrypoint, load_extension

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


def complete(record, case):
    count = len(record["messages"])
    if case.get("partner_type") == "environment":
        return record.get("done") is True and 0 < count <= 2 * case["exchanges"] and not count % 2
    return count == 2 * case["exchanges"]


def check_record(record, case):
    history = record["messages"]
    if case.get("partner_type") == "environment":
        valid = (
            isinstance(record.get("partner_state"), dict)
            and type(record.get("done")) is bool
            and (not record["done"] or complete(record, case))
        )
    else:
        valid = isinstance(record.get("goal"), str) and Teacher.validate(record["goal"]).strip()
    if (
        not valid
        or record["case"] != case
        or len(history) > 2 * case["exchanges"]
        or record["state"]["turn"] != len(history) // 2
        or record["state"]["seed"] != case["character_seed"]
        or any(
            m["role"] != ("user", "assistant")[i % 2] or not m["content"].strip()
            for i, m in enumerate(history)
        )
    ):
        raise ValueError(f"Inconsistent saved conversation {case['id']}")
    for message in history:
        Teacher.validate(message["content"])


async def conversation(
    path, case, sim, partner_teacher, character_teacher, profile=partner.DEFAULT
):
    """Compatibility entry point for the original two-teacher simulator."""
    await episode(path, case, sim, partner.Persona(partner_teacher, profile), character_teacher)


async def episode(path, case, sim, source, teacher, create_agent=None):
    if path.exists():
        record = json.loads(path.read_text())
        check_record(record, case)
        if create_agent and not isinstance(record.get("agent_state"), dict):
            raise ValueError("Missing agent state for this episode")
    else:
        record = {
            "case": case,
            "messages": [],
            "state": asdict(sim.initialize(case["character_seed"])),
            **await source.initialize(case),
        }
        if create_agent:
            record["agent_state"] = {}
        save(path, record)

    if complete(record, case):
        return
    if create_agent:
        from dramatist.simulation import harness

        agent = create_agent()
        model = harness.teacher_model(teacher)

    history = record["messages"]
    while not complete(record, case):
        if len(history) % 2 == 0:
            text = await source.next_input(case, record)
            if text is None:
                if not complete(record, case):
                    raise ValueError("Partner stopped without completing the episode")
                save(path, record)
                break
            if not Teacher.validate(text).strip():
                raise ValueError("Empty Partner observation")
            history.append({"role": "user", "content": text})
            save(path, record)

        # Commit graph and private tool state only alongside a successful public output.
        turn = sim.step(State(**record["state"]), history[-1]["content"])
        if create_agent:
            reply = await harness.act(agent, model, turn, history, record["agent_state"], SAMPLING)
        else:
            reply = await teacher.complete(turn.messages(history))
        if not Teacher.validate(reply).strip():
            raise ValueError("Empty character reply")
        history.append({"role": "assistant", "content": reply})
        record["state"] = asdict(turn.state)
        save(path, record)


async def run(args, cases, config):
    character, folder = profiles(args)
    harness = entrypoint(character, "harness")
    create_agent = load_extension(harness, "create_agent") if harness else None
    if cases[0].get("partner_type") == "environment":
        observe = load_extension(entrypoint(folder, "environment"), "observe")
    else:
        observe = None
        profile = partner.Profile(folder)
    sim = CharacterSimulator(character, config=config)
    slots = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=180) as client:

        async def one(case):
            async with slots:
                if observe:
                    source = Environment(observe)
                else:
                    partner_teacher = Teacher(
                        client, args.partner_url, case["partner_model"], "partner"
                    )
                    source = partner.Persona(partner_teacher, profile)
                teacher = Teacher(client, args.character_url, case["character_model"], "character")
                path = record_path(args.output, case)
                await episode(path, case, sim, source, teacher, create_agent)
                print(f"Complete {path.name}", flush=True)

        async with asyncio.TaskGroup() as group:
            for case in cases:
                group.create_task(one(case))
