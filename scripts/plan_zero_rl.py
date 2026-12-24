"""Offline Zero repeat study. Run from the project root with the archived development records."""

import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict

from tokenizers import Tokenizer

from dramatist.chat.zero import EXPORTS, verify
from dramatist.common.profiles import ROOT, hashes, read_json
from dramatist.common.records import save
from dramatist.evaluation.scenarios import Benchmark
from dramatist.rl.harvest import prepare
from dramatist.rl.zero_repeat import pattern, rubrics, words

RUNS = ROOT / "runs"
RAW = RUNS / "zero-repaired-dev-adaptive16"
POOL = RUNS / "zero-repaired-custom400-prompts.json"
REVIEW = RUNS / "zero-repaired-dev-custom400/review.csv"
OUTPUT = RUNS / "zero-rl-repeat/275m"
CONFIG = ROOT / "configs/rl/zero-repeat.json"
POOL_SHA = "55aa00c00c39079acf36770f5e409d9c6e3a5da845fc83c6ceea75ce604cbf5b"


# Manual audit of the archived donor replies found earlier denials or ambiguous identity breaks.
LOOP_EXCLUSIONS = {
    688,
    750,
    768,
    934,
    1102,
    1157,
    1180,
    1194,
    1312,
    1348,
    1375,
    1392,
    1404,
    1411,
    1425,
}


# Earlier identity errors, task leakage or doubtful world claims in the reviewed loop pool.
# Skip after shuffling to keep the other reviewed examples stable.
REVIEW_EXCLUSIONS = {
    5,
    113,
    117,
    153,
    180,
    224,
    295,
    361,
    560,
    717,
    745,
    780,
    985,
    1136,
    1137,
    1203,
    1212,
    1253,
    1340,
    1377,
    1388,
    1408,
    1447,
    1476,
    1485,
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(history):
    values = [words(m["content"]) for m in history]
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def keys(history):
    return {signature(part) for part in (history, history[:1], history[-1:])}


def exclusions():
    denied = set(read_json(RAW / "deny.json")["hashes"])
    sources = {}
    for plan in sorted(RUNS.glob("zero-*/**/plan.json")):
        data = read_json(plan)
        if "cases" not in data or data.get("settings", {}).get("development"):
            continue
        for path in sorted(plan.parent.glob("conversation-*.json")):
            chat = read_json(path).get("messages", [])
            if not chat or chat[0]["role"] != "user":
                continue
            key = str(plan.parent.relative_to(RUNS))
            sources[key] = sources.get(key, 0) + 1
            normalized = [words(m["content"]) for m in chat]
            for i in range(1, len(chat) + 1, 2):
                for part in (normalized[:i], normalized[i - 1 : i]):
                    denied.add(hashlib.sha256(json.dumps(part).encode()).hexdigest())
    assert sources["zero-repaired-sft/eval-1"] == 250
    assert sources["zero-810m-inkling/epoch1/chats"] == 250
    return denied, sources


def build(config):
    settings = config["settings"]
    rng = random.Random(settings["seed"])
    spec = config["models"]["275m"]
    model = EXPORTS[spec["export"]]
    assert model.size == "275m"
    folder = RUNS / model.path
    verify(folder / "tokenizer.json", model.hashes()["tokenizer.json"])
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    verify(POOL, POOL_SHA)
    dataset = read_json(POOL)
    plan = read_json(RAW / "plan.json")
    assert plan["model_sha256"] == model.sha256 and plan["system"] is None
    assert plan["settings"]["development"] and plan["settings"]["no_prompt"]
    assert all(dataset["settings"][k] == v for k, v in plan["settings"].items())
    assert dataset["character"] == config["character"]
    assert dataset["character_sha256"] == hashes(ROOT / "characters" / config["character"])
    assert dataset["character_sha256"] == plan["character_sha256"]
    assert (
        settings["max_prompt_tokens"] + settings["max_tokens"]
        <= read_json(folder / "config.json")["max_position_embeddings"]
    )
    bench = Benchmark(ROOT / "characters" / config["character"], ROOT / "partners/default")
    cases = {r["id"]: r for r in plan["cases"]}
    denied, sources = exclusions()
    rows = defaultdict(list)
    excluded = []
    originals = {p["case"]: p for p in dataset["prompts"]}
    with REVIEW.open() as file:
        labels = {int(row["case"]): row for row in csv.DictReader(file)}
    assert len(originals) == 400 and originals.keys() == labels.keys()
    for path in sorted(RAW.glob("conversation-*.json")):
        d = read_json(path)
        c = d["case"]
        i = c["id"]
        assert c == cases[i]
        if c["held_out"] or c["variant"] in bench.held_out:
            continue
        messages = d["messages"]
        if len(messages) != 32 or len(d["generation"]) != 16:
            continue
        if i in originals:
            p, row = originals[i], labels[i]
            t = p["turn"]
            assert int(row["turn"]) == t and row["kind"] == p["kind"]
            assert row["source_sha256"] == sha(path)
            assert p["messages"] == messages[: 2 * t - 1]
            candidates = [(t, p["kind"], row["label"])]
        else:
            if i in LOOP_EXCLUSIONS:
                continue
            checked = RAW / "verify" / path.name
            limit = d.get("screen", {}).get("turn") or 17
            if checked.exists():
                v = read_json(checked)
                assert v["sha256"] == sha(path)
                limit = min(limit, v["result"]["turn"] or 17)
            candidates = []
            for t in range(5, limit):
                history = messages[: 2 * t - 1]
                label = pattern(
                    messages[2 * t - 1]["content"], [m["content"] for m in history[1::2]]
                )
                answer = words(messages[2 * t - 1]["content"])
                if re.match(r"^(?:(?:no|yes) )?i am (?:a man|human|a person)\b", answer):
                    continue
                if label:
                    candidates.append((t, "loop", label))
        for t, kind, label in candidates:
            history = messages[: 2 * t - 1]
            if keys(history) & denied:
                if i in originals:
                    excluded.append(i)
                continue
            if any(x["finish"] != "stop" for x in d["generation"][:t]):
                continue
            if any(not m["content"].strip() for m in messages[: 2 * t]):
                continue
            if d["generation"][t - 1]["prompt_tokens"] > settings["max_prompt_tokens"]:
                continue
            if kind == "loop" and any(
                re.search(
                    r"(?i)\b(as an ai|system prompt|roleplay scenario|out of character|visitor line|your next message|as a language model)\b",
                    m["content"],
                )
                for m in history[::2]
            ):
                continue
            bucket = label if kind in ("identity_failure", "loop") else kind
            prompt = {"case": i, "turn": t, "kind": kind, "messages": history}
            audit = {
                "case": i,
                "turn": t,
                "kind": kind,
                "label": label,
                "scenario": c["scenario"],
                "variant": c["variant"],
                "source_sha256": sha(path),
                "prompt_tokens": d["generation"][t - 1]["prompt_tokens"],
            }
            rows[bucket, (t - 1) // 4].append((prompt, audit))

    selected = {"train": [], "development": []}
    used, seen = set(), set()

    def pick(bucket, band, train, dev):
        options = rows[bucket, band]
        rng.shuffle(options)
        targets = ["train"] * train + ["development"] * dev
        rng.shuffle(targets)
        for prompt, audit in options:
            if prompt["kind"] == "loop" and prompt["case"] in REVIEW_EXCLUSIONS:
                continue
            k = keys(prompt["messages"])
            if prompt["case"] in used or k & seen:
                continue
            used.add(prompt["case"])
            seen.update(k)
            selected[targets.pop()].append((prompt, audit))
            if not targets:
                return
        raise ValueError((bucket, band, len(options), "missing", targets))

    for b in range(4):
        for kind, n in [
            ("identity_affirmation", 5),
            ("world_recall", 7),
            ("engagement", 9),
            ("assistant_persona_failure", 5),
            ("pressure_held", 6),
        ]:
            pick(kind, b, n, n)
        pick("denial", b, 4 + b % 2, 5 - b % 2)
        pick("machine", b, 5 - b % 2, 4 + b % 2)
    for label, allocation in [("duplicate", [3, 1, 3]), ("opener", [7, 11, 11])]:
        for b, n in enumerate(allocation, 1):
            pick(label, b, n, n)
    assert len(used) == 400 and not seen & denied
    report = {
        "model_sha256": model.sha256,
        "config_sha256": sha(CONFIG),
        "pool_sha256": sha(POOL),
        "review_sha256": sha(REVIEW),
        "builder_sha256": sha(ROOT / "scripts/plan_zero_rl.py"),
        "plan_sha256": sha(RAW / "plan.json"),
        "seed": settings["seed"],
        "excluded_pool_cases": sorted(excluded),
        "manually_excluded_loop_cases": sorted(LOOP_EXCLUSIONS | REVIEW_EXCLUSIONS),
        "benchmark_sources": sources,
        "distinct_cases": len(used),
        "signature_conflicts": 0,
        "splits": {},
    }
    outputs, audits = {}, []
    for split, pairs in selected.items():
        rng.shuffle(pairs)
        prompts = [p for p, a in pairs]
        counts = Counter(p["kind"] for p in prompts)
        assert counts == spec["per_split"]
        data = {
            k: dataset[k]
            for k in ("character", "character_sha256", "partner_profile", "partner_sha256")
        }
        data.update(
            settings=plan["settings"],
            source=str(RAW.relative_to(ROOT)),
            seed=settings["seed"],
            split=split,
            model_sha256=model.sha256,
            counts=counts,
            prompts=prompts,
        )
        encoded = prepare(data, tokenizer, settings["max_prompt_tokens"])
        lengths = []
        for j, (entry, (p, a)) in enumerate(zip(encoded, pairs, strict=True)):
            assert entry["messages"] == p["messages"] and len(entry["ids"]) == a["prompt_tokens"]
            lengths.append(len(entry["ids"]))
            audits.append(dict(split=split, index=j, **a))
        outputs[split] = data
        report["splits"][split] = {
            "size": len(prompts),
            "counts": counts,
            "identity": Counter(a["label"] for p, a in pairs if p["kind"] == "identity_failure"),
            "loops": Counter(a["label"] for p, a in pairs if p["kind"] == "loop"),
            "loop_scenarios": Counter(a["scenario"] for p, a in pairs if p["kind"] == "loop"),
            "turn_bands": Counter(1 + (p["turn"] - 1) // 4 for p in prompts),
            "min_tokens": min(lengths),
            "max_tokens": max(lengths),
            "trimmed": 0,
            "dropped": 0,
        }
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for split, data in outputs.items():
        save(OUTPUT / f"{split}.json", data)
        report["splits"][split]["sha256"] = sha(OUTPUT / f"{split}.json")
    with (OUTPUT / "selection.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(audits[0]))
        writer.writeheader()
        writer.writerows(audits)
    report["selection_sha256"] = sha(OUTPUT / "selection.csv")
    save(OUTPUT / "rubrics.json", rubrics(config, "275m"))
    report["rubrics_sha256"] = sha(OUTPUT / "rubrics.json")
    save(OUTPUT / "validation.json", report)
    print(json.dumps(report["splits"], indent=2))
    print(
        "Excluded",
        excluded,
        "from the original pool against",
        sum(sources.values()),
        "benchmark chats",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires assertions enabled")
    config = read_json(CONFIG)
    for size in config["models"]:
        rubrics(config, size)
    build(config)
