"""Run SFT on a single Modal GPU from the repository root."""

import hashlib
import os
from pathlib import Path

import modal

from dramatist.training.reference import model_reference, reference_hashes

app = modal.App("dramatist-sft")
volume = modal.Volume.from_name("dramatist-sft", create_if_missing=True)


def training_image(size):
    base, revision = model_reference(size)
    files = [*reference_hashes(size), "tokenizer.json", "tokenizer_config.json"]
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("build-essential")
        .pip_install(
            "torch==2.11.0",
            "transformers==5.15.1",
            "flash-linear-attention==0.5.2",
            "wandb==0.31.3",
        )
        .run_commands(
            'python -c "from huggingface_hub import snapshot_download; '
            f"snapshot_download('{base}', revision='{revision}', local_dir='/base', "
            f'allow_patterns={files!r})"'
        )
        .add_local_python_source("dramatist")
    )


def run_training(args, packs, valid):
    from dramatist.training.cuda import train

    args.output = Path("/outputs") / args.output
    volume.reload()
    if not args.resume:
        args.output.mkdir(parents=True, exist_ok=False)
    elif not (args.output / "recovery.pt").is_file():
        raise FileNotFoundError(f"No recovery state in {args.output}")
    try:
        train(args, Path("/base"), packs, valid, volume.commit)
    finally:
        volume.commit()  # Persist the finished W&B run, including offline history.


def main():
    from huggingface_hub import hf_hub_download

    from dramatist.cli.train import parse_args, prepare_data

    args, path = parse_args(modal=True)
    base, revision = model_reference(args.size)
    print(f"{base} — {'LoRA' if args.lora else 'full'} SFT, {args.micro_tokens} microbatch tokens")
    source = Path(hf_hub_download(base, "tokenizer.json", revision=revision)).parent
    with path.open("rb") as f:
        args.data_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    packs, valid = prepare_data(args, path, source)
    if args.plan_only:
        return
    worker = app.function(
        image=training_image(args.size),
        secrets=[modal.Secret.from_name("wandb")],
        gpu=os.environ.get("DRAMATIST_GPU", "A100-80GB"),
        memory=16384 if args.size in ("1.4b", "2.7b") else 8192,
        volumes={"/outputs": volume},
        timeout=24 * 3600,
        serialized=True,
    )(run_training)
    with modal.enable_output(), app.run():
        worker.remote(args, packs, valid)


if __name__ == "__main__":
    main()
