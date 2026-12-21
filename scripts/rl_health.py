"""Import aggregate metrics from a pre-W&B RL run into Weights & Biases."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from dramatist.training.tracking import rl_metrics, training_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    if (folder / "wandb-id").exists():
        parser.error("This directory already has a W&B run")
    plan = json.loads((folder / "plan.json").read_text())
    args = SimpleNamespace(output=folder, **plan["settings"])
    last = folder / f"step-{args.steps:04d}.json"
    if not last.exists() or "metrics" not in json.loads(last.read_text()):
        parser.error("Expected a completed legacy RL run with saved step metrics")
    with training_run(
        args,
        "rl",
        character=plan["character"],
        reward_version=plan.get("reward", {}).get("version", "v1"),
    ) as run:
        for step in range(1, args.steps + 1):
            path = folder / f"step-{step:04d}.json"
            batch = json.loads(path.read_text())
            run.log(rl_metrics(batch, batch["metrics"]))


if __name__ == "__main__":
    main()
