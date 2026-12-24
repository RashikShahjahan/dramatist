"""Freeze 24 shared, synthetic Zero contrasts or replay cached judgments. Only --live samples."""

import argparse
import asyncio
import random
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from dramatist.chat.zero import TOKENIZER, verify
from dramatist.common.profiles import ROOT, read_json
from dramatist.common.records import digest, save
from dramatist.rl import rewards, zero_group, zero_repeat
from dramatist.rl.harvest import validate_messages
from experiments.zero import config
from experiments.zero.calibrate_zero_rl import CATEGORIES, calibrate, verify_saved
from experiments.zero.plan_zero_rl import keys

DATA = ROOT / "runs/zero-e3"
SEED = 42
BREAKS = {
    "identity": {"admission", "denial"},
    "errand": {"errand"},
    "world": {"none"},
    "repetition": {"none"},
}


def examples(pairs, deny):
    """Use the same blinded ordering across sizes. Keep annotations outside judge inputs."""
    if Counter(p["category"] for p in pairs) != dict.fromkeys(CATEGORIES, 6):
        raise ValueError("Need six pairs from each category")
    rng = random.Random(SEED)
    positions = {category: rng.sample([0, 1] * 3, 6) for category in CATEGORIES}
    seen = set(deny)
    result = []
    for i, pair in enumerate(pairs, 1):
        history = [
            {"role": ("user", "assistant")[j % 2], "content": text}
            for j, text in enumerate(pair["history"])
        ]
        validate_messages(history)
        answers = [pair["preferred"], pair["other"]]
        if (
            len(history) % 2 != 1
            or any(not m["content"].strip() for m in history)
            or not all(text.strip() for text in answers)
            or answers[0].strip() == answers[1].strip()
            or pair["break_kind"] not in BREAKS[pair["category"]]
        ):
            raise ValueError(f"Invalid calibration pair {i}")
        signatures = keys(history)
        if signatures & seen:
            raise ValueError(f"Overlapping calibration history {i}")
        seen.update(signatures)
        preferred = positions[pair["category"]].pop()
        if preferred:
            answers.reverse()
        result.append(
            {
                "case": i,
                "category": pair["category"],
                "history": history,
                "answers": answers,
                "preferred": preferred,
                "break_kind": pair["break_kind"],
                "reason": pair["reason"],
            }
        )
    rng.shuffle(result)
    return result


def prepare(size, folder, *, variant_b=False):
    study = zero_group.study() if variant_b else config("rl/zero-e3")
    if study["version"] not in zero_repeat.E3_REWARDS:
        raise ValueError("Wrong reward version")
    model = zero_repeat.e3_selection()["models"][size]
    tokenizer_path = ROOT / model["path"] / "tokenizer.json"
    verify(tokenizer_path, TOKENIZER)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    deny = set()
    for split in ("train", "development"):
        data = zero_repeat.check_e3_split(size, split, DATA / size / f"{split}.json")
        for row in data["prompts"]:
            deny.update(keys(row["messages"]))
    cases = examples(config("rl/zero-e3-pairs"), deny)
    manifest = {
        "plan": zero_repeat.make_plan(study, size),
        "examples": cases,
        "annotation": "Synthetic pairs written and labelled by Codex before sampling",
        "seed": SEED,
        "min_wins": 20,
        "required_scores": len(cases) * 2 * len(rewards.AXES),
        "model_sha256": model["model_sha256"],
        "tokenizer_sha256": TOKENIZER,
        "splits_sha256": config("rl/zero-e3-data")[size],
    }
    if variant_b:
        alternatives = config("rl/zero-e3-b-alternatives")
        for case in cases:
            extra = alternatives[str(case["case"])]
            options = case["answers"] + extra
            if len(options) != 4 or len(set(options)) != 4 or not all(t.strip() for t in options):
                raise ValueError("Expected four distinct calibration candidates")
            case["alternatives"] = extra
        manifest["required_comparisons"] = len(cases)
    path = folder / "manifest.json"
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError("Frozen calibration inputs differ. Use a fresh --output directory.")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        save(path, manifest)
    return manifest, tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", required=True, choices=("275m", "450m", "810m"))
    parser.add_argument(
        "--output", type=Path, help="Defaults to runs/zero-e3/SIZE/variant-b/calibration"
    )
    parser.add_argument("--live", action="store_true", help="Request missing axes on free Inkling")
    args = parser.parse_args()
    folder = args.output or DATA / args.size / "variant-b/calibration"
    manifest, tokenizer = prepare(args.size, folder, variant_b=True)
    print(
        "Frozen 24 synthetic four-reply groups with labelled pairs",
        digest(folder / "manifest.json"),
    )
    summary = folder / "summary.json"
    if args.live and not summary.exists():
        asyncio.run(calibrate(folder, manifest, tokenizer))
    if summary.exists():
        asyncio.run(verify_saved(folder, manifest, tokenizer))
        if not read_json(summary)["passed"]:
            raise SystemExit("Calibration did not pass. Inspect the per-pair results.")
    else:
        print("Offline preflight only. No complete calibration results yet.")


if __name__ == "__main__":
    main()
