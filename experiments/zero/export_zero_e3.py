"""Export reviewed development draws as answer-free GRPO splits, or validate the frozen splits."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from zipfile import ZIP_DEFLATED, ZipFile

from tokenizers import Tokenizer

from dramatist.chat.zero import TOKENIZER, verify
from dramatist.common.profiles import ROOT, hashes, read_json
from dramatist.common.records import digest, save
from dramatist.evaluation.scenarios import Benchmark
from dramatist.rl import zero_group, zero_repeat
from dramatist.rl.harvest import prepare, validate_messages
from experiments.zero import config
from experiments.zero.collect_zero_e3 import DECODE, OUTPUT, SEED, STUDY
from experiments.zero.plan_zero_rl import RUNS, keys
from experiments.zero.zero_e3_visitors import FACTS, SPLITS, TOPICS, denylist, sig

PINS = ROOT / "experiments/zero/rl/zero-e3-data.json"
BUDGET = STUDY["settings"]["max_prompt_tokens"]


def candidate(row, record, seed, size, label):
    """Use one branch per visitor. Keep the withheld answer in the local audit only."""
    case = row["case"]
    messages, stats = record["messages"], record["generation"]
    if record["case"] != case or len(messages) != 2 * len(stats) or not stats:
        raise ValueError(f"Missing or mismatched draw for {case}")
    validate_messages(messages)
    if any(s["finish"] != "stop" for s in stats) or any(
        not m["content"].strip() or "<|" in m["content"] for m in messages
    ):
        return None
    if [m["content"] for m in messages[::2]] != row["lines"] or any(
        s["seed"] != random.Random(f"{seed}/{size}/{case}/{t}").getrandbits(32)
        for t, s in enumerate(stats, 1)
    ):
        raise ValueError(f"Visitor or seed mismatch in {case}")
    history = messages[:-1]
    answer = messages[-1]["content"]
    previous = [m["content"] for m in history[1::2]]
    repeated = zero_repeat.pattern(answer, previous)
    if any(zero_repeat.questions(answer) & zero_repeat.questions(text) for text in previous):
        repeated = repeated or "question"
    audit = {
        "variant": row["variant"],
        "review": label,
        "repeat": repeated,
        "prompt_tokens": stats[-1]["prompt_tokens"],
        "withheld": answer,
    }
    prompt = {"case": case, "kind": row["kind"], "turn": len(stats), "messages": history}
    return prompt, audit


def pool(folder, size, source):
    rows = defaultdict(list)
    seen = set()
    held = Benchmark().held_out
    for wave, directory in enumerate((folder, folder / "retries", folder / "focused")):
        if wave == 2 and not directory.exists():
            continue
        manifest = read_json(directory / "collection.json")
        review = read_json(directory / "review.json")
        verify(directory / "visitors.json", manifest["visitors_sha256"])
        if (
            manifest["size"] != size
            or manifest["model_sha256"] != source["model_sha256"]
            or manifest["system"] is not None
            or manifest["settings"] != DECODE
            or manifest["seed"] != SEED + wave
        ):
            raise ValueError("Mismatched collection manifest")
        for row in read_json(directory / "visitors.json"):
            case = row["case"]
            if case in review["exclude"]:
                continue
            if row["variant"] in held or row["split"] not in SPLITS:
                raise ValueError("Reserved or invalid development case")
            path = directory / "draws" / f"{case}.json"
            label = next((k for k, ids in review.items() if k != "turns" and case in ids), None)
            record = read_json(path)
            turn = review.get("turns", {}).get(str(case))
            if turn is not None:
                record["messages"] = record["messages"][: 2 * turn]
                record["generation"] = record["generation"][:turn]
                row = dict(row, lines=row["lines"][:turn])
            pair = candidate(row, record, manifest["seed"], size, label)
            if not pair or pair[1]["prompt_tokens"] > BUDGET:
                continue
            if case in seen:
                raise ValueError(f"Two eligible branches for {case}")
            seen.add(case)
            pair[1].update(draw=str(path.relative_to(ROOT)), sha256=digest(path))
            rows[row["split"], row["kind"]].append(pair)
    return rows


def build(size):
    folder = OUTPUT / size
    model = zero_repeat.e3_selection()["models"][size]
    rows = pool(folder, size, model)
    rng = random.Random(STUDY["settings"]["seed"])
    audits = []
    pins = {}
    for split in SPLITS:
        selected = []
        counts = STUDY["models"][size]["per_split"]
        for kind, n in counts.items():
            options = rows[split, kind]
            if len(options) < n:
                raise ValueError(f"{size}/{split}/{kind} only has {len(options)} of {n} cases")
            # A training-only supplement must never alter the held-out draw or its order.
            original = [pair for pair in options if "/focused/" not in pair[1]["draw"]]
            rng.shuffle(original)
            options = original + [pair for pair in options if "/focused/" in pair[1]["draw"]]
            # Preserve observed failures and overlaps, then retain a seeded mix of controls.
            options.sort(
                key=lambda pair: (
                    not pair[1]["review"],
                    not pair[1]["repeat"],
                    "/focused/" not in pair[1]["draw"],
                )
            )
            selected.extend(options[:n])
        rng.shuffle(selected)
        prompts = []
        for index, (p, a) in enumerate(selected):
            prompts.append(p)
            audits.append(
                dict(split=split, index=index, case=p["case"], turn=p["turn"], kind=p["kind"], **a)
            )
        data = {
            "reward_version": STUDY["version"],
            "split": split,
            "source": str(folder.relative_to(ROOT)),
            "settings": dict(development=True, no_prompt=True, **DECODE),
            "character": STUDY["character"],
            "character_sha256": hashes(ROOT / "characters" / STUDY["character"]),
            "model_sha256": model["model_sha256"],
            "seed": STUDY["settings"]["seed"],
            "counts": counts,
            "prompts": prompts,
        }
        path = folder / f"{split}.json"
        if path.exists() and read_json(path) != data:
            raise ValueError(f"Refusing to replace changed split {path}")
        save(path, data)
        pins[split] = digest(path)
    with (folder / "selection.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(audits[0]))
        writer.writeheader()
        writer.writerows(audits)
    return pins


def validate_split(size, split, data, tokenizer, denied, seen, *, counts=None):
    counts = counts or STUDY["models"][size]["per_split"]
    rows = data["prompts"]
    if (
        data["split"] != split
        or data["counts"] != counts
        or Counter(p["kind"] for p in rows) != counts
        or data["character"] != STUDY["character"]
        or data["character_sha256"] != hashes(ROOT / "characters" / data["character"])
    ):
        raise ValueError(f"Invalid {size} {split} profile or counts")
    encoded = prepare(data, tokenizer, BUDGET)
    user_lines, lengths = set(), []
    for row, actual in zip(rows, encoded, strict=True):
        history = row["messages"]
        user_keys = {sig(m["content"]) for m in history[::2]}
        if (
            set(row) != {"case", "kind", "turn", "messages"}
            or any(set(m) != {"role", "content"} or not m["content"].strip() for m in history)
            or row["turn"] * 2 - 1 != len(history)
            or actual["messages"] != history
            or row["case"] in seen
            or keys(history) & seen
            or keys(history) & denied
            or user_keys & denied
        ):
            raise ValueError(f"Trimmed, overlapping or invalid example {size}/{row['case']}")
        seen.update(keys(history) | {row["case"]})
        user_lines.update(user_keys)
        lengths.append(len(actual["ids"]))
    return user_lines, lengths


def validate():
    denied, sources = denylist()
    # Screen every user turn, including prompts that only occur inside a longer history.
    with (RUNS / "sft-repair/screened.jsonl").open() as f:
        for line in f:
            denied.update(sig(m["content"]) for m in json.loads(line)["messages"][::2])
    for pair in config("rl/zero-e3-pairs"):
        denied.update(sig(text) for text in pair["history"][::2])
    user_lines = defaultdict(set)
    cases = set()
    reports = {}
    for size, model in zero_repeat.e3_selection()["models"].items():
        folder = OUTPUT / size
        tokenizer_path = ROOT / model["path"] / "tokenizer.json"
        verify(tokenizer_path, TOKENIZER)
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        with (folder / "selection.csv").open() as f:
            audit = list(csv.DictReader(f))
        seen, results = set(), {}
        for split in SPLITS:
            data = zero_repeat.check_e3_split(size, split, folder / f"{split}.json")
            lines, lengths = validate_split(size, split, data, tokenizer, denied, seen)
            user_lines[split].update(lines)
            entries = [a for a in audit if a["split"] == split]
            topics = Counter()
            for row, a, length in zip(data["prompts"], entries, lengths, strict=True):
                path = ROOT / a["draw"]
                verify(path, a["sha256"])
                raw = read_json(path)
                if (
                    row["case"] in cases
                    or row["case"] != raw["case"]
                    or row["case"] != int(a["case"])
                    or row["messages"] != raw["messages"][: 2 * row["turn"] - 1]
                    or a["withheld"] != raw["messages"][2 * row["turn"] - 1]["content"]
                    or int(a["prompt_tokens"]) != length
                    or raw["generation"][row["turn"] - 1]["prompt_tokens"] != length
                ):
                    raise ValueError(f"Incorrect provenance in {size} case {row['case']}")
                cases.add(row["case"])
                if row["kind"] == "world_recall":
                    topics[a["variant"]] += 1
            if topics != dict(zip(TOPICS, FACTS[size], strict=True)):
                raise ValueError(f"Factual balance changed for {size}")
            results[split] = {
                "sha256": digest(folder / f"{split}.json"),
                "counts": data["counts"],
                "fact_topics": topics,
                "turns": Counter(r["turn"] for r in data["prompts"]),
                "min_tokens": min(lengths),
                "max_tokens": max(lengths),
                "identity_review": Counter(
                    a["review"] for a in entries if a["review"] in ("admission", "denial")
                ),
                "lexical_overlap": Counter(a["repeat"] for a in entries if a["repeat"]),
            }
        reports[size] = {
            "splits": results,
            "model_sha256": model["model_sha256"],
            "selection_sha256": digest(folder / "selection.csv"),
            "benchmark_sources": sources,
        }
    if user_lines["train"] & user_lines["development"] or len(cases) != 1200:
        raise ValueError("Cross-split user turn or repeated parent")
    for size, report in reports.items():
        folder = OUTPUT / size
        save(folder / "rubrics.json", zero_repeat.rubrics(STUDY, size))
        save(folder / "validation.json", report)
        for split, values in report["splits"].items():
            print(
                size,
                split,
                sum(values["counts"].values()),
                values["min_tokens"],
                values["max_tokens"],
                values["identity_review"],
                values["lexical_overlap"],
            )
    print(len(cases), "unique cases;", sum(sources.values()), "archived conversations checked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Export from reviewed local draws")
    args = parser.parse_args()
    if args.build:
        pins = {size: build(size) for size in STUDY["models"]}
        if PINS.exists() and read_json(PINS) != pins:
            raise ValueError("Refusing to replace existing split hashes")
        save(PINS, pins)
    validate()
    study = zero_group.study()
    with ZipFile(OUTPUT / "zero-e3-b-datasets.zip", "w", ZIP_DEFLATED) as archive:
        for size in study["models"]:
            folder = OUTPUT / size / "variant-b"
            folder.mkdir(exist_ok=True)
            rubric = folder / "rubrics.json"
            save(rubric, zero_repeat.make_plan(study, size))
            archive.write(rubric, rubric.relative_to(ROOT))
            for name in (*SPLITS, "validation"):
                path = OUTPUT / size / f"{name}.json"
                archive.write(path, path.relative_to(ROOT))
        archive.writestr(
            "runs/zero-e3/variant-b.json", json.dumps(study, indent=2, ensure_ascii=False)
        )
        for file in (PINS, ROOT / "experiments/zero/rl/zero-rl-selection.json"):
            archive.write(file, file.relative_to(ROOT))


if __name__ == "__main__":
    main()
