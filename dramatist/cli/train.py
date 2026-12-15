"""Train an Olmicro chat model with MLX-LM."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import GatedRepoError
from tokenizers import Tokenizer

from dramatist.common.profiles import profile_args, read_json, resolve
from dramatist.training.dataset import read_data
from dramatist.training.lora import PRESETS
from dramatist.training.trainer import BASE, REVISION, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    profile_args(parser, partner=False)
    parser.add_argument("--preset", choices=PRESETS, default="A")
    parser.add_argument("--model", type=Path, help="Local Olmicro checkpoint folder")
    parser.add_argument(
        "--data", type=Path, help="Local messages JSONL instead of profile dataset on HF"
    )
    parser.add_argument("--output", type=Path, help="New directory (default runs/<preset>)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--batch-size", type=int, default=16, help="Sequences per update, accumulated one at a time"
    )
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--pack", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--val-size", type=int, default=0, help="Hold out this many conversations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="Read only the first N conversations")
    parser.add_argument(
        "--max-steps", type=int, help="Cap optimizer updates and shorten the schedule"
    )
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or not 64 <= args.max_length <= 65536:
        parser.error("Use positive epochs and batch size, and a length between 64 and 65536")
    if args.val_size < 0 or any(n is not None and n < 1 for n in (args.limit, args.max_steps)):
        parser.error("Use nonnegative val-size and positive limit/max-steps")
    args.output = args.output or Path("runs") / args.preset
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error(f"Choose a fresh --output directory. {args.output} is in use.")
    dataset = read_json(resolve("characters", args.character) / "character.json").get("dataset")
    if not args.data and not dataset:
        parser.error("Supply --data for this character")
    try:
        path = args.data or Path(hf_hub_download(dataset, "train.jsonl", repo_type="dataset"))
    except GatedRepoError:
        parser.error(
            f"Request access at https://huggingface.co/datasets/{dataset} and run "
            "'hf auth login', or pass --data /path/to/train.jsonl"
        )
    source = args.model or Path(
        snapshot_download(
            BASE,
            revision=REVISION,
            allow_patterns=[
                "model.safetensors",
                "config.json",
                "tokenizer*.json",
                "*_olmicro.py",
            ],
        )
    )
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    if any(tokenizer.token_to_id(t) is None for t in ("<|im_start|>", "<|im_end|>")):
        parser.error("Tokenizer must include the ChatML special tokens")
    packs, valid = read_data(path, tokenizer, args)
    train(args, source, packs, valid)


if __name__ == "__main__":
    main()
