"""Persist one matched experiment. Add descendants without regenerating the parent."""

import hashlib
import json
from pathlib import Path

import numpy as np

from dramatist.common.profiles import config, read_json
from dramatist.common.records import save

TEMPERATURE = 0.7
MAX_TOKENS = 100


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    tmp.replace(path)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def checkpoint(path):
    return {
        file: digest(path / file) for file in ("config.json", "tokenizer.json", "model.safetensors")
    }


def prepare(root, character, path, seed):
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    from dramatist.training.trainer import BASE, REVISION

    from .inference import generate, open_model

    if root.exists():
        raise ValueError(f"Choose a fresh --output. {root} already exists")
    if not path:
        path = Path(
            snapshot_download(
                BASE,
                revision=REVISION,
                allow_patterns=["model.safetensors", "config.json", "tokenizer*.json"],
            )
        )
    questions = config("interpretability/questions")
    all_questions = questions["extraction"] + questions["steering"]
    if (len(questions["extraction"]), len(questions["steering"])) != (200, 100) or len(
        {q.strip().casefold() for q in all_questions}
    ) != 300:
        raise ValueError("Expected 200 extraction and 100 disjoint steering questions")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    model = open_model(path)
    system = (character / "control.md").read_text().strip()
    print("Generating 200 unprompted base responses", flush=True)
    references = generate(model, tokenizer, questions["extraction"], seed)
    if any(not row["ids"] for row in references):
        raise ValueError("Empty reference response. Retry prepare with a different --seed")
    root.mkdir(parents=True)
    for split, items in questions.items():
        write_rows(root / f"{split}-questions.jsonl", items)
    write_rows(root / "reference-responses.jsonl", references)
    save(
        root / "plan.json",
        {
            "character": character.name,
            "system": system,
            "seed": seed,
            "base": str(path.resolve()),
            "base_sha256": checkpoint(path),
            "files": {f.name: digest(f) for f in root.glob("*.jsonl")},
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
            "resamples": 200,
            "layers": len(model.layers),
            "width": model.args.hidden_size,
            "checkpoints": {},
        },
    )


def plan_for(root, character):
    plan = read_json(root / "plan.json")
    if (plan["temperature"], plan["max_tokens"]) != (TEMPERATURE, MAX_TOKENS):
        raise ValueError("Generation settings changed since prepare")
    if (
        character.name != plan["character"]
        or (character / "control.md").read_text().strip() != plan["system"]
    ):
        raise ValueError("Character or control prompt differs from prepare")
    for name, sha in plan["files"].items():
        if digest(root / name) != sha:
            raise ValueError(f"Input changed since prepare: {name}")
    return plan


def base_path(plan):
    path = Path(plan["base"])
    if checkpoint(path) != plan["base_sha256"]:
        raise ValueError("Base checkpoint changed since prepare")
    return path


def validate_child(plan, name, path):
    hashes = checkpoint(path)
    if any(hashes[f] != plan["base_sha256"][f] for f in ("config.json", "tokenizer.json")):
        raise ValueError(f"{name} must share the base config and tokenizer")
    if hashes["model.safetensors"] == plan["base_sha256"]["model.safetensors"]:
        raise ValueError(f"{name} is identical to base")
    if name in plan["checkpoints"] and plan["checkpoints"][name]["sha256"] != hashes:
        raise ValueError(f"Cannot replace {name} in this run")
    metadata = path / "training.json"
    info = read_json(metadata) if metadata.exists() else {}
    if name == "rl":
        parent = plan["checkpoints"]["sft"]["sha256"]
        if hashes == parent or info.get("model_sha256", parent) != parent:
            raise ValueError("Expected an RL checkpoint descended from the selected SFT")
    elif "model_sha256" in info:
        raise ValueError("Use --rl for a reinforcement learning checkpoint")
    elif (
        info.get("revision")
        and Path(plan["base"]).parent.name == "snapshots"
        and info["revision"] != Path(plan["base"]).name
    ):
        raise ValueError("SFT base revision differs from the extraction parent")
    return hashes


def extract(root, plan, sft, rl):
    from tokenizers import Tokenizer

    from .inference import measure, open_model, prompt_ids

    base = base_path(plan)
    references = read_rows(root / "reference-responses.jsonl")
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    folder = root / "activations"
    folder.mkdir(exist_ok=True)
    if rl and not (sft or "sft" in plan["checkpoints"]):
        raise ValueError("Extract the parent --sft before or alongside --rl")
    for name, path in (("base", base), ("prompt", base), ("sft", sft), ("rl", rl)):
        if path is None:
            continue
        target = folder / f"{name}.npy"
        child = name in ("sft", "rl")
        if child:
            hashes = validate_child(plan, name, path)
        if target.exists() and (not child or name in plan["checkpoints"]):
            continue
        print(f"Extracting {name} on {len(references)} responses", flush=True)
        model = open_model(path)
        system = plan["system"] if name == "prompt" else ""
        states = np.stack(
            [
                measure(model, prompt_ids(tokenizer, row["question"], system), row["ids"])
                for row in references
            ]
        )
        del model
        if not np.isfinite(states).all():
            raise ValueError(f"Nonfinite activations for {name}")
        tmp = folder / f"{name}.tmp.npy"
        np.save(tmp, states)
        tmp.replace(target)
        if child:
            plan["checkpoints"][name] = {"path": str(path.resolve()), "sha256": hashes}
            save(root / "plan.json", plan)
