"""Freeze the 380-history training sets using the local Modal draws and original split pins."""

import csv
import json
import random
from collections import Counter, defaultdict
from zipfile import ZIP_DEFLATED, ZipFile

from tokenizers import Tokenizer

from dramatist.chat.zero import TOKENIZER, verify
from dramatist.common.profiles import ROOT, read_json
from dramatist.common.records import digest, save
from dramatist.evaluation.scenarios import Benchmark
from dramatist.rl import zero_group, zero_repeat
from experiments.zero.collect_zero_e3 import DECODE, OUTPUT
from experiments.zero.expand_zero_e3 import DEST, DRAW_SEED, scale, screening
from experiments.zero.export_zero_e3 import BUDGET, candidate, validate_split
from experiments.zero.zero_e3_visitors import FACTS, TOPICS, sig

PINS = ROOT / "experiments/zero/rl/zero-e3-380.json"


def options(size, blocked):
    folder = DEST / size
    source = zero_repeat.e3_selection()["models"][size]
    manifest = read_json(folder / "collection.json")
    verify(folder / "visitors.json", manifest["visitors_sha256"])
    if (
        manifest["size"] != size
        or manifest["model_sha256"] != source["model_sha256"]
        or manifest["system"] is not None
        or manifest["settings"] != DECODE
        or manifest["seed"] != DRAW_SEED
    ):
        raise ValueError("Mismatched collection manifest")
    review = read_json(folder / "review.json")
    held = Benchmark().held_out
    groups = defaultdict(list)
    for row in read_json(folder / "visitors.json"):
        case = row["case"]
        if row["split"] != "train" or row["variant"] in held:
            raise ValueError(f"Reserved case {case}")
        if case in review["exclude"] or any(sig(x) in blocked for x in row["lines"]):
            continue
        path = folder / "draws" / f"{case}.json"
        raw = read_json(path)
        # End immediately before a reviewed early break. Never condition on that reply.
        turn = review["turns"].get(str(case), len(row["lines"]))
        if turn < 2 and row["kind"].endswith("_followup"):
            raise ValueError("Follow-up needs a prior exchange")
        pair = candidate(
            dict(row, lines=row["lines"][:turn]),
            dict(raw, messages=raw["messages"][: 2 * turn], generation=raw["generation"][:turn]),
            DRAW_SEED,
            size,
            "modal",
        )
        if pair is None or pair[1]["prompt_tokens"] > BUDGET:
            continue
        prompt, audit = pair
        audit.update(draw=str(path.relative_to(ROOT)), sha256=digest(path))
        group = row["variant"] if row["kind"] == "world_recall" else row["kind"]
        groups[group].append((prompt, audit))
    return groups


def select(size, original, blocked):
    counts = scale(original["counts"], 380)
    extra = Counter(counts) - Counter(original["counts"])
    extra.update(scale(dict(zip(TOPICS, FACTS[size], strict=True)), extra.pop("world_recall")))
    groups = options(size, blocked)
    selected = []
    for key, n in extra.items():
        rows = groups[key]
        if len(rows) < n:
            raise ValueError(f"{size} {key} only {len(rows)} of {n}")
        # Draw order is already seeded. Preserve evidence of loops alongside controls.
        rows.sort(key=lambda pair: (not pair[1]["repeat"], pair[0]["turn"] == 1))
        selected.extend(rows[:n])
    random.Random(f"{DRAW_SEED}/{size}/train").shuffle(selected)
    return dict(
        original,
        dataset=zero_group.EXPANDED,
        counts=counts,
        source=str((DEST / size).relative_to(ROOT)),
        prompts=original["prompts"] + [p for p, _ in selected],
    ), selected


def freeze():
    denied = screening()
    matched = read_json(DEST / "matched-deny.json")
    if matched["conversations"] < 1500:
        raise ValueError("Missing matched benchmark records")
    blocked = denied.union(matched["hashes"])
    cases, train, dev = set(), set(), set()
    pins = {}
    for size, model in zero_repeat.e3_selection()["models"].items():
        folder = DEST / size
        base = OUTPUT / size
        original = zero_repeat.check_e3_split(size, "train", base / "train.json")
        held = zero_repeat.check_e3_split(size, "development", base / "development.json")
        data, selected = select(size, original, blocked)
        tokenizer_path = ROOT / model["path"] / "tokenizer.json"
        verify(tokenizer_path, TOKENIZER)
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        seen = set()
        user, lengths = validate_split(
            size, "train", data, tokenizer, denied, seen, counts=scale(original["counts"], 380)
        )
        train.update(user)
        dev.update(validate_split(size, "development", held, tokenizer, denied, seen)[0])
        cases.update(row["case"] for split in (data, held) for row in split["prompts"])
        if data["prompts"][:200] != original["prompts"] or len(selected) != 180:
            raise ValueError("Changed original prompts or wrong number of additions")
        with (base / "selection.csv").open() as f:
            audit = [a for a in csv.DictReader(f) if a["split"] == "train"]
        for index, (p, a) in enumerate(selected, 200):
            if lengths[index] != a["prompt_tokens"]:
                raise ValueError(f"Token mismatch at {p['case']}")
            audit.append(
                dict(
                    split="train", index=index, case=p["case"], turn=p["turn"], kind=p["kind"], **a
                )
            )
        for row, entry in zip(data["prompts"], audit, strict=True):
            path = ROOT / entry["draw"]
            verify(path, entry["sha256"])
            raw = read_json(path)
            end = 2 * row["turn"] - 1
            if (
                raw["case"] != row["case"]
                or raw["messages"][:end] != row["messages"]
                or raw["messages"][end]["content"] != entry["withheld"]
            ):
                raise ValueError("Mismatched source history")
        with (folder / "selection.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(audit[0]))
            writer.writeheader()
            writer.writerows(audit)
        path = folder / "train.json"
        if PINS.exists() and path.exists() and read_json(path) != data:
            raise ValueError(f"Refusing to overwrite {path}")
        save(path, data)
        (folder / "development.json").write_bytes((base / "development.json").read_bytes())
        pins[size] = {
            "train": digest(path),
            "development": digest(folder / "development.json"),
            "counts": data["counts"],
        }
        report = dict(
            **pins[size],
            base_train=digest(base / "train.json"),
            added=len(selected),
            turns=Counter(row["turn"] for row in data["prompts"]),
            min_tokens=min(lengths),
            max_tokens=max(lengths),
            model_sha256=model["model_sha256"],
            matched_conversations=matched["conversations"],
            selection_sha256=digest(folder / "selection.csv"),
            collection_sha256=digest(folder / "collection.json"),
        )
        save(folder / "validation.json", report)
        print(size, len(data["prompts"]), report["turns"], max(lengths))
    if train & dev or len(cases) != 1740:
        raise ValueError("Cross-split visitor turn or repeated parent")
    if PINS.exists() and read_json(PINS) != pins:
        raise ValueError("Frozen hashes changed")
    save(PINS, pins)
    study = zero_group.study(zero_group.EXPANDED)
    with ZipFile(DEST / "zero-e3-380.zip", "w", ZIP_DEFLATED) as archive:
        for size in study["models"]:
            folder = DEST / size
            (folder / "variant-b").mkdir(exist_ok=True)
            save(folder / "variant-b/rubrics.json", zero_repeat.make_plan(study, size))
            for name in ("train", "development", "validation", "variant-b/rubrics"):
                path = folder / f"{name}.json"
                archive.write(path, path.relative_to(ROOT))
        archive.writestr(
            "runs/zero-e3-380/variant-b.json", json.dumps(study, indent=2, ensure_ascii=False)
        )
        for path in (PINS, PINS.with_name("zero-rl-selection.json")):
            archive.write(path, path.relative_to(ROOT))


if __name__ == "__main__":
    freeze()
