"""Full BF16 One SFT on Apple Silicon using a continuous 64K filter export."""

import argparse
import json
import math
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

from dramatist.common.profiles import config
from dramatist.common.records import digest, save
from dramatist.simulation.experience import CONTEXT
from dramatist.training.one import read_export
from dramatist.training.reference import BASE, REVISION, reference_hashes, verify_reference

from .journal import load_codec


def prepare(args):
    if not args.plan_only and (args.output is None or args.output.exists()):
        raise ValueError("Provide a fresh --output directory")
    args.summary_sha256 = digest(args.data / "summary.json")
    tokenizer = load_codec(args.model / "tokenizer.json" if args.model else None).tokenizer
    training, valid = read_export(args.data, tokenizer, smoke=args.smoke)
    per_epoch = math.ceil(len(training) / args.batch_size)
    steps = args.epochs * per_epoch
    updates = min(steps, args.max_steps or steps)
    args.checkpoints = math.ceil(updates / per_epoch)
    plan = {
        "base": BASE,
        "revision": REVISION,
        "context": CONTEXT,
        "smoke": args.smoke,
        "train_windows": len(training),
        "train_targets_per_epoch": sum(len(pos) for _, pos in training),
        "validation_windows": len(valid),
        "validation_targets": sum(len(pos) for _, pos in valid),
        "updates": updates,
        "checkpoints": args.checkpoints,
    }
    print(json.dumps(plan, indent=2), flush=True)
    return [[row] for row in training], valid


def run(args, packs, valid):
    import mlx.core as mx

    from dramatist.models.olmicro import model as olmicro
    from dramatist.training.loss import window_loss
    from dramatist.training.trainer import train

    source = args.model or Path(
        snapshot_download(
            BASE,
            revision=REVISION,
            allow_patterns=[*reference_hashes("275m"), "tokenizer.json", "tokenizer_config.json"],
            token=False,
        )
    )
    verify_reference(source, "275m")
    if not (source / "tokenizer_config.json").is_file():
        raise ValueError("Missing tokenizer_config.json in base model")
    parent = next(p for p in args.output.parents if p.exists())
    required = args.checkpoints * sum(
        (source / name).stat().st_size for name in ("model.safetensors", "tokenizer.json")
    )
    if shutil.disk_usage(parent).free < required:
        raise ValueError(f"Allow at least {required / 2**30:.2f} GiB for checkpoints alone")
    # Limit outstanding Metal work on Macs sharing memory with other processes.
    mx.set_memory_limit(5 * 2**30)
    dest, loss = train(args, source, packs, valid, loss_fn=window_loss)
    if args.smoke:
        mx.clear_cache()
        model = olmicro.load(dest)
        model.eval()
        reloaded = window_loss(model, valid).item() / len(valid[0][1])
        if not math.isclose(loss, reloaded, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"Reload changed validation loss from {loss} to {reloaded}")
        result = {"validation_loss": loss, "reloaded_loss": reloaded, "checkpoint": dest.name}
        save(args.output / "smoke.json", result)
        print(json.dumps(result), flush=True)


def main(argv=None):
    defaults = config("training/default")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("data", type=Path, help="Directory from experiments.one.sft filter")
    parser.add_argument("--output", type=Path, help="New run directory, required for training")
    parser.add_argument("--model", type=Path, help="Local copy of the pinned Olmicro 275M base")
    parser.add_argument("--plan-only", action="store_true", help="Check shards without MLX or W&B")
    parser.add_argument("--smoke", action="store_true", help="One qualification update and reload")
    parser.add_argument("--epochs", type=int, default=1, help="Passes over training windows")
    parser.add_argument("--batch-size", type=int, default=1, help="Windows accumulated per update")
    parser.add_argument("--max-steps", type=int, help="Cap updates and shorten the schedule")
    parser.add_argument("--seed", type=int, default=defaults["seed"], help="Training shuffle seed")
    parser.add_argument(
        "--learning-rate", type=float, default=defaults["learning_rate"], help="Peak AdamW rate"
    )
    parser.set_defaults(character="one", size="275m", max_length=CONTEXT)
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size) < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("Use positive epochs, batch size and max steps")
    if args.smoke and (args.epochs != 1 or args.batch_size != 1 or args.max_steps not in (None, 1)):
        parser.error("--smoke uses one window and one update")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Use a positive finite learning rate")
    try:
        packs, valid = prepare(args)
        if not args.plan_only:
            run(args, packs, valid)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
