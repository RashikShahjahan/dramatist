"""Analyse and filter one completed generation run locally."""

import asyncio
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict

import regex

from dramatist.common.profiles import DEFAULTS, config, hashes, read_json, resolve
from dramatist.common.records import record_path, save
from dramatist.simulation.character import CharacterSimulator, Config

from .analysis import Corpus, bleu, compression, counts, replay
from .deduplication import Deduplicator
from .generation import Teacher, complete
from .markers import MARKERS, judged_dialogues
from .review import review

RULES = (
    "conversation_shape",
    "surface",
    *MARKERS.values(),
    "length",
    "compression",
    "self_bleu",
    "embedding_dedup",
)


def valid_shape(messages, exchanges):
    return (
        isinstance(messages, list)
        and len(messages) == 2 * exchanges
        and exchanges > 0
        and all(
            isinstance(m, dict)
            and m.get("role") == ("user", "assistant")[i % 2]
            and isinstance(m.get("content"), str)
            and m["content"].strip()
            for i, m in enumerate(messages)
        )
    )


def contains_json(text):
    """Match embedded JSON objects and arrays, including fenced output."""
    decoder = json.JSONDecoder()
    for start in re.finditer(r"[\[{]", text):
        try:
            decoder.raw_decode(text, start.start())
        except json.JSONDecodeError:
            continue
        return True
    return False


def violation(user, reply, grams, index, rules, finding):
    # Partner text is unconstrained apart from corruption already checked by generation.
    try:
        Teacher.validate(user)
        Teacher.validate(reply)
    except ValueError:
        return "surface"
    if finding and finding["turn"] == index + 1:
        return finding["rule"]
    surface = reply
    for pattern, replacement in rules.get("surface_replacements", []):
        surface = re.sub(pattern, replacement, surface)
    if (
        (rules["surface"] and regex.search(rules["surface"], surface, regex.IGNORECASE))
        or (rules.get("reject_json") and contains_json(surface))
        or (rules.get("endings") and reply.rstrip()[-1] not in rules["endings"])
        or any(
            c.isalpha() and rules["alphabet"] and rules["alphabet"] not in unicodedata.name(c, "")
            for c in reply
        )
    ):
        return "surface"
    # Punctuation-only replies have no unigrams.
    size = grams[index][0].total() if grams[index] else 0
    if rules["max_words"] is not None and size > rules["max_words"]:
        return "length"
    if len(reply) >= rules["compression_chars"] and compression(reply) < rules["min_compression"]:
        return "compression"
    if size >= rules["bleu_words"] and bleu(grams[index], grams[:index]) >= rules["max_bleu"]:
        return "self_bleu"
    return None


class Filter:
    def __init__(self, sim, capacity):
        self.sim = sim
        self.rules = config("generation/filters")
        path = sim.character / "filters.json"
        if path.exists():
            self.rules.update(read_json(path))
        self.raw = Corpus(sim)
        self.kept = Corpus(sim)
        self.dedup = Deduplicator(capacity, self.rules["similarity"])

    def apply(self, case, messages, finding=None):
        if not valid_shape(messages, case["exchanges"]):
            return 0, "conversation_shape"
        replies = [m["content"] for m in messages[1::2]]
        grams = [counts(r) for r in replies]
        trace = list(replay(self.sim, case["character_seed"], messages))
        text = "\n".join(replies)
        encoder = self.sim.encoder
        vector = encoder.document(text) if encoder else None
        self.raw.add(replies, grams, trace, vector)

        for i, reply in enumerate(replies):
            rule = violation(messages[2 * i]["content"], reply, grams, i, self.rules, finding)
            if rule:
                if not i:
                    return 0, rule
                replies = replies[:i]
                text = "\n".join(replies)
                vector = encoder.document(text) if encoder else None
                break
        # Identical actions can be appropriate responses to different observations.
        if case.get("partner_type") == "environment":
            duplicate = self.dedup.duplicate(
                json.dumps([m["content"] for m in messages[: 2 * len(replies)]]), None
            )
        else:
            duplicate = self.dedup.duplicate(text, vector)
        if duplicate:
            return 0, "embedding_dedup"
        keep = len(replies)
        self.kept.add(replies, grams[:keep], trace[:keep], vector)
        return keep, rule


def dialogues(directory, cases):
    for case in cases:
        path = record_path(directory, case)
        record = json.loads(path.read_text())
        if record["case"] != case:
            raise ValueError(f"{path} does not match plan")
        messages = record.get("messages")
        if case.get("partner_type") == "environment":
            if not isinstance(messages, list) or not complete(record, case):
                yield case, None
                continue
            case = dict(case, exchanges=len(messages) // 2)
        yield case, messages if valid_shape(messages, case["exchanges"]) else None


def run(directory):
    return asyncio.run(run_async(directory))


async def run_async(directory, judge=None):
    plan = json.loads((directory / "plan.json").read_text())
    character = resolve("characters", plan.get("character", DEFAULTS["character"]))
    actual = hashes(character)
    for name, digest in plan["character_sha256"].items():
        if name not in {"filters.json", "markers.md"} and actual.get(name) != digest:
            raise ValueError(f"Cannot replay this run with a different {name}")
    cases = plan["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Expected a nonempty plan with unique case IDs")
    sim = CharacterSimulator(character, config=Config(**plan["character_config"]))
    pipeline = Filter(sim, len(cases))
    model = pipeline.rules["marker_model"]
    rubric = (character / "markers.md").read_text() if model else None
    outcomes = Counter()
    rules = {key: {"rejected": 0, "truncated": 0} for key in RULES}
    examples = defaultdict(list)
    rng = random.Random(plan["seed"])
    output = directory / "filtered"
    output.mkdir(exist_ok=True)
    tmp = output / "train.jsonl.tmp"
    with tmp.open("w") as train:
        async for case, messages, finding in judged_dialogues(
            directory,
            model,
            rubric,
            dialogues(directory, cases),
            judge,
        ):
            keep, rule = pipeline.apply(case, messages, finding)
            action = "rejected" if not keep else "truncated" if rule else "passed"
            outcomes[action] += 1
            if rule:
                rules[rule][action] += 1
            if keep:
                public = [{k: m[k] for k in ("role", "content")} for m in messages[: 2 * keep]]
                train.write(json.dumps({"messages": public}, ensure_ascii=False) + "\n")

            # Retain a bounded, reproducible sample for each outcome and rule.
            group = examples[action, rule]
            count = rules[rule][action] if rule else outcomes[action]
            slot = rng.randrange(count) if count > 5 else count - 1
            if slot < 5:
                group[slot : slot + 1] = [(case["id"], messages, keep)]

    report = {
        "input": len(cases),
        "marker_model": pipeline.rules["marker_model"],
        "passed": outcomes["passed"],
        "truncated": outcomes["truncated"],
        "rejected": outcomes["rejected"],
        "rules": rules,
        "raw": pipeline.raw.report(),
        "filtered": pipeline.kept.report(),
    }
    # Check corpus balance without discarding naturally short or long conversations.
    lengths = report["filtered"]["words"]
    rules["length_distribution"] = (
        "no replies"
        if not lengths
        else "unconfigured"
        if not {"p10_max", "p90_min"} <= pipeline.rules.keys()
        else "review"
        if lengths["p10"] > pipeline.rules["p10_max"] or lengths["p90"] < pipeline.rules["p90_min"]
        else "ok"
    )
    save(output / "summary.json", report)
    metadata = character / "character.json"
    name = read_json(metadata).get("name", character.name) if metadata.exists() else character.name
    (output / "review.html").write_text(review(report, examples, name))
    tmp.replace(output / "train.jsonl")
    return report
