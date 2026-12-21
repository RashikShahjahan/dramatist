"""One Weights & Biases run per training output directory."""

import os
from contextlib import contextmanager
from pathlib import Path

import wandb


@contextmanager
def training_run(args, job, **details):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "wandb-id"
    run_id = marker.read_text().strip() if marker.exists() else None
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in {"output", "resume", "plan_only", "judge_url"}
    }
    with wandb.init(
        project=os.getenv("WANDB_PROJECT", "dramatist"),
        name=os.getenv("WANDB_NAME", output.name),
        job_type=job,
        dir=str(output),
        config={**config, **details},
        id=run_id,
        resume="allow" if run_id else None,
    ) as run:
        if not run_id and not run.disabled:
            marker.write_text(run.id)
        # Optimizer steps can restart from a recovery checkpoint.
        run.define_metric("step")
        run.define_metric("*", step_metric="step")
        yield run


def sft_metrics(step, epoch, loss, tokens, lr, rate, peak):
    return {
        "step": step,
        "train/epoch": epoch,
        "train/loss": loss,
        "train/targets": tokens,
        "train/lr": lr,
        "train/tokens_per_second": rate,
        "train/peak_memory_gb": peak / 1e9,
    }


def rl_metrics(batch, metrics):
    groups = batch["groups"]
    replies = [r for g in groups for r in g["replies"]]
    n = len(replies)
    return {
        "step": batch["step"],
        **{f"train/{k}": v for k, v in metrics.items() if k != "dimensions" and v is not None},
        **{f"judge/{k}": v for k, v in metrics.get("dimensions", {}).items() if v is not None},
        "rollout/mean_reply_tokens": metrics["tokens"] / n,
        "rollout/tied_groups_pct": 100 * metrics["tied_groups"] / len(groups),
        "rollout/empty_pct": 100 * metrics["empty"] / n,
        "rollout/truncated_pct": 100 * metrics["truncated"] / n,
        "rollout/repeated_opening_pct": 100
        * sum(r["text"].strip().startswith("I am a man.") for r in replies)
        / n,
    }
