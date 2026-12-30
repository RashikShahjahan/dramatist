"""Fine-tune all Olmicro parameters on chat conversations with MLX-LM."""

import argparse
import math
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import GatedRepoError
from tokenizers import Tokenizer

from dramatist.common.profiles import config, profile_args, read_json, resolve
from dramatist.training.dataset import read_data
from dramatist.training.reference import MODELS, model_reference


def parse_args(argv=None, *, modal=False):
    defaults = config("training/default")
    parser = argparse.ArgumentParser(
        description="Supervised fine-tuning on Modal" if modal else __doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    profile_args(parser, partner=False)
    models = parser.add_mutually_exclusive_group()
    models.add_argument(
        "--size", type=str.lower, choices=tuple(MODELS), default="275m", help="Olmicro base size"
    )
    if modal:
        parser.set_defaults(model=None)
        parser.add_argument(
            "--check-every",
            type=int,
            default=20,
            help="Steps between recovery saves and validation checks (0 disables)",
        )
        parser.add_argument(
            "--check-size", type=int, default=64, help="Held-out conversations per quick check"
        )
        parser.add_argument(
            "--resume", action="store_true", help="Restore the latest recovery state in --output"
        )
        parser.add_argument(
            "--lora",
            action="store_true",
            help="Moving Castles LoRA with full embeddings and output head",
        )
        parser.add_argument(
            "--micro-tokens",
            type=int,
            help="Maximum padded tokens per GPU microbatch",
        )
        parser.add_argument(
            "--plan-only", action="store_true", help="Prepare data locally and exit"
        )
    else:
        models.add_argument("--model", type=Path, help="Local Olmicro checkpoint folder")
    parser.add_argument(
        "--data", type=Path, help="Local messages JSONL instead of profile dataset on HF"
    )
    parser.add_argument("--output", type=Path, default=Path("runs/sft"), help="New run directory")
    rate_help = f"Peak AdamW rate (default {defaults['learning_rate']:g}"
    if modal:
        for size, rate in defaults["lora_learning_rates"].items():
            rate_help += f", {rate:g} for {size} LoRA"
    parser.add_argument(
        "--learning-rate", type=float, default=argparse.SUPPRESS, help=rate_help + ")"
    )
    parser.add_argument("--epochs", type=int, default=defaults["epochs"], help="Training epochs")
    parser.add_argument(
        "--batch-size", type=int, default=defaults["batch_size"], help="Sequences per update"
    )
    parser.add_argument(
        "--max-length", type=int, default=defaults["max_length"], help="Tokens per sequence"
    )
    parser.add_argument(
        "--pack",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pack short windows together",
    )
    parser.add_argument("--val-size", type=int, default=0, help="Hold out this many conversations")
    parser.add_argument("--seed", type=int, default=defaults["seed"], help="Random seed")
    parser.add_argument("--limit", type=int, help="Read only the first N conversations")
    parser.add_argument(
        "--max-steps", type=int, help="Cap optimizer updates and shorten the schedule"
    )
    args = parser.parse_args(argv)
    if args.model is not None:
        args.size = None
    if not hasattr(args, "learning_rate"):
        rates = defaults["lora_learning_rates"] if modal and args.lora else {}
        args.learning_rate = rates.get(args.size, defaults["learning_rate"])
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Use a positive finite learning rate")
    if min(args.epochs, args.batch_size) < 1 or not 64 <= args.max_length <= 65536:
        parser.error("Use positive epochs and batch size, and a length between 64 and 65536")
    if args.val_size < 0 or any(n is not None and n < 1 for n in (args.limit, args.max_steps)):
        parser.error("Use nonnegative val-size and positive limit/max-steps")
    if modal:
        if args.check_every < 0 or args.check_size < 1:
            parser.error("Use nonnegative --check-every and positive --check-size")
        if args.output.is_absolute() or ".." in args.output.parts or not args.output.parts:
            parser.error("Use a relative output path inside the Modal volume")
        if args.micro_tokens is None:
            args.micro_tokens = (
                args.max_length
                if args.lora or args.size in ("810m", "1.4b", "2.7b")
                else max(16384, args.max_length)
            )
        if args.micro_tokens < args.max_length:
            parser.error("--micro-tokens must be at least --max-length")
    elif args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error(f"Choose a fresh --output directory. {args.output} is in use.")
    if args.data:
        return args, args.data
    metadata = resolve("characters", args.character) / "character.json"
    dataset = read_json(metadata).get("dataset") if metadata.exists() else None
    if not dataset:
        parser.error("Supply --data for this character")
    try:
        path = Path(hf_hub_download(dataset, "train.jsonl", repo_type="dataset"))
    except GatedRepoError:
        parser.error(
            f"Request access at https://huggingface.co/datasets/{dataset} and run "
            "'hf auth login', or pass --data /path/to/train.jsonl"
        )
    return args, path


def prepare_data(args, path, source):
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    if any(tokenizer.token_to_id(t) is None for t in ("<|im_start|>", "<|im_end|>")):
        raise ValueError("Tokenizer must include the ChatML special tokens")
    return read_data(path, tokenizer, args)


def main():
    args, path = parse_args()

    from dramatist.training.trainer import train

    base, revision = model_reference(args.size) if args.size else (None, None)
    source = args.model or Path(
        snapshot_download(
            base,
            revision=revision,
            allow_patterns=[
                "model.safetensors",
                "config.json",
                "tokenizer*.json",
                "*_olmicro.py",
            ],
        )
    )
    packs, valid = prepare_data(args, path, source)
    train(args, source, packs, valid)


if __name__ == "__main__":
    main()
