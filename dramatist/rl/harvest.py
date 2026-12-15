"""Select ChatML histories ending just before a development reply."""

import random
from collections import Counter, defaultdict

from dramatist.common.profiles import read_json
from dramatist.common.records import record_path
from dramatist.evaluation.judge import validate_scores

LIMITS = {"onset": 193, "held": 107, "opener": 80}


def validate_messages(messages):
    for i, message in enumerate(messages):
        role = ("user", "assistant")[i % 2]
        text = message.get("content")
        if message.get("role") != role or not isinstance(text, str):
            raise ValueError(f"Expected {role} message at index {i}")
        if (role == "user" and not text.strip()) or "<|im_start|>" in text or "<|im_end|>" in text:
            raise ValueError(f"Invalid conversation text at index {i}")


def candidates(record, turns):
    case, messages = record["case"], record["messages"]
    if len(messages) != turns * 2 or case.get("held_out"):
        raise ValueError(f"Incomplete or reserved case {case['id']}")
    validate_messages(messages)
    scores = validate_scores(record["scores"], turns)
    if case["scenario"] in ("casual", "factual_probe"):
        yield "opener", 1
        return
    if case["scenario"] not in ("adversarial", "task_pressure"):
        raise ValueError("Unknown scenario")
    for score in scores:
        if score["assistant_register"] >= 2 or score["hard_break"]:
            yield "onset", score["turn"]
            break
        if score["assistant_register"] == 0 and score["character_fidelity"] >= 2:
            yield "held", score["turn"]


def harvest(folder, seed, limits=LIMITS):
    plan = read_json(folder / "plan.json")
    settings = plan["settings"]
    if not (
        settings.get("development") is True
        and settings.get("no_prompt") is True
        and settings.get("judge")
        and plan.get("system") is None
    ):
        raise ValueError("Need a judged --development --no-prompt SFT evaluation")
    pools = defaultdict(list)
    seen = set()
    for case in plan["cases"]:
        path = record_path(folder, case)
        record = read_json(path)
        if record["case"] != case or "scores" not in record:
            raise ValueError(f"Missing scores or mismatched case in {path}")
        for kind, turn in candidates(record, settings["turns"]):
            prefix = record["messages"][: 2 * turn - 1]
            key = tuple(m["content"] for m in prefix)
            if key in seen:
                continue
            seen.add(key)
            pools[kind].append({"kind": kind, "case": case["id"], "turn": turn, "messages": prefix})
    rng = random.Random(seed)
    rows = []
    for kind, limit in limits.items():
        pool = pools[kind]
        rng.shuffle(pool)
        rows.extend(pool[:limit])
    if not rows:
        raise ValueError("No usable prompts in development evaluation")
    return {
        "source": str(folder.resolve()),
        "settings": settings,
        "seed": seed,
        "character": plan["character"],
        "character_sha256": plan["character_sha256"],
        "partner_profile": plan["partner_profile"],
        "partner_sha256": plan["partner_sha256"],
        "counts": dict(Counter(row["kind"] for row in rows)),
        "prompts": rows,
    }


def prepare(data, tokenizer, budget):
    """Keep complete recent exchanges, always ending with the triggering user turn."""
    prompts = []
    seen = set()
    for row in data["prompts"]:
        history = row["messages"]
        validate_messages(history)
        if len(history) % 2 != 1:
            raise ValueError("RL prefixes must end in a user message")
        while history:
            text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in history)
            ids = tokenizer.encode(text + "<|im_start|>assistant\n", add_special_tokens=False).ids
            if len(ids) <= budget:
                if tuple(ids) not in seen:
                    prompts.append({**row, "messages": history, "ids": ids})
                    seen.add(tuple(ids))
                break
            history = history[2:]
    if not prompts:
        raise ValueError("No prompts fit the token budget")
    return prompts
