"""Synchronous on-policy updates with resumable rollout and judge records."""

import asyncio
import itertools
import math
import random
import re
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_map, tree_map_with_path

from dramatist.common.profiles import read_json
from dramatist.common.records import save
from dramatist.models.olmicro import model as olmicro
from dramatist.training.checkpoint import export
from dramatist.training.optimizer import lr_factor
from dramatist.training.tracking import rl_metrics, training_run

from . import zero_group, zero_repeat
from .lora import attach_lora, merge_lora
from .loss import advantages, log_probs, loss
from .rewards import WEIGHTS, assess
from .rollout import sample


def models(args):
    policy = olmicro.load(args.model)
    reference = olmicro.load(args.model)
    reference.freeze()
    reference.eval()
    reference.set_dtype(mx.bfloat16)
    attach_lora(policy, args.rank, args.alpha, args.dropout)
    policy.set_dtype(mx.bfloat16)
    params = tree_flatten(policy.trainable_parameters())
    if len(params) != 14 * len(policy.layers) or any(
        not name.endswith((".lora_a", ".lora_b")) for name, _ in params
    ):
        raise RuntimeError("Expected seven trainable LoRA pairs per layer")
    mx.eval(policy.parameters(), reference.parameters())
    return policy, reference


async def collect(path, policy, tokenizer, prompts, indices, judge, plan, args, step):
    if path.exists():
        batch = read_json(path)
        if (
            batch["step"] != step
            or [group["index"] for group in batch["groups"]] != indices
            or any(
                group["prompt"] != prompts[group["index"]] or len(group["replies"]) != args.rollouts
                for group in batch["groups"]
            )
        ):
            raise ValueError(f"Rollouts do not match schedule in {path}")
    else:
        rng = random.Random(f"{args.seed}/{step}")
        groups = []
        for i in indices:
            prompt = prompts[i]
            rows = sample(
                policy,
                prompt["ids"],
                tokenizer,
                args.rollouts,
                args.max_tokens,
                rng.getrandbits(32),
            )
            groups.append({"index": i, "prompt": prompt, "replies": rows})
        batch = {"step": step, "groups": groups}
        save(path, batch)

    slots = asyncio.Semaphore(args.concurrency)
    version = plan.get("reward", {}).get("version")
    historical = version in (zero_repeat.VERSION, zero_repeat.E3_VERSION)
    bank = zero_repeat.recent_replies(path.parent, step) if historical else ()

    def persist():
        save(path, batch)

    async def judge_one(history, row, diversity):
        async with slots:
            await assess(judge, plan, history, row, persist, bank=bank, diversity=diversity)

    async def judge_group(group):
        history = group["prompt"]["messages"]
        rows = group["replies"]
        scores = [None] * len(rows)
        if version == zero_group.VERSION:
            async with slots:
                scores = await zero_group.compare(
                    judge, plan, history, [r["text"] for r in rows], group, persist
                )
        async with asyncio.TaskGroup() as tasks:
            for row, score in zip(rows, scores, strict=True):
                tasks.create_task(judge_one(history, row, score))

    async with asyncio.TaskGroup() as tasks:
        for group in batch["groups"]:
            tasks.create_task(judge_group(group))
    for group in batch["groups"]:
        rows = group["replies"]
        relative = advantages([r["reward"] for r in rows])
        for row, value in zip(rows, relative, strict=True):
            row["advantage"] = value
    save(path, batch)
    return batch


def gradients(policy, reference, batch, args):
    policy.train()
    value_and_grad = nn.value_and_grad(policy, loss)
    grads = None
    total = kl = tokens = 0
    rows = []
    for group in batch["groups"]:
        prompt = group["prompt"]["ids"]
        for row in group["replies"]:
            rows.append(row)
            tokens += len(row["tokens"])
            ref = log_probs(reference, prompt, row["tokens"])
            delta = ref - mx.array(row["old"])
            kl += (mx.exp(delta) - 1 - delta).sum().item()
            value, grad = value_and_grad(policy, prompt, row, ref, args)
            total += value.item()
            if grads is None:
                grads = tree_map(lambda g: g.astype(mx.float32), grad)
            else:
                grads = tree_map(lambda a, g: a + g, grads, grad)
            mx.eval(grads)
    finite = mx.stack([mx.isfinite(g).all() for _, g in tree_flatten(grads)])
    if not math.isfinite(total) or not math.isfinite(kl) or not finite.all().item():
        raise FloatingPointError(f"Nonfinite loss, KL or gradients at step {batch['step']}")
    bigrams = [
        pair
        for row in rows
        for pair in itertools.pairwise(re.findall(r"\w+", row["text"].casefold()))
    ]
    metrics = {
        "loss": total / tokens,
        "kl": kl / tokens,
        "tokens": tokens,
        "reward": fmean(r["reward"] for r in rows),
        "fidelity": fmean(r["score"] / 10 for r in rows),
        "penalty": fmean(r["penalty"] for r in rows),
        "distinct_2": len(set(bigrams)) / len(bigrams) if bigrams else None,
        "mean_reply_characters": fmean(len(r["text"]) for r in rows),
        "empty": sum(not r["text"].strip() for r in rows),
        "truncated": sum(r["finish"] == "length" for r in rows),
        "tied_groups": sum(all(r["advantage"] == 0 for r in g["replies"]) for g in batch["groups"]),
    }
    if "deductions" in rows[0]:
        metrics["split_zero_votes"] = sum(0 < r["zero_votes"] < 4 for r in rows)
        for key in ("within", "duplicate", "opener", "question", "motif", "length"):
            metrics[f"deduction_{key}"] = fmean(r["deductions"].get(key, 0) for r in rows)
    if "axis_scores" in rows[0]:
        metrics["dimensions"] = {
            key: fmean(r["axis_scores"][key] for r in rows) for key in rows[0]["axis_scores"]
        }
        if "diversity" in rows[0]:
            metrics["dimensions"]["diversity"] = fmean(r["diversity"] for r in rows)
    elif "break_category" in rows[0]:
        ratings = [r["rating"] for r in rows if "rating" in r]
        metrics["hard_breaks"] = sum(r["break_category"] != "none" for r in rows)
        metrics["proposed_breaks"] = sum(r["break_category"] != "none" for r in ratings)
        metrics["dimensions"] = {}
        for key in (*WEIGHTS, "factual_consistency"):
            values = [r[key] for r in ratings if r[key] is not None]
            metrics["dimensions"][key] = fmean(values) if values else None
    return tree_map(lambda g: g / tokens, grads), metrics


def preserve_state(latest, step):
    """Atomic replacement of latest keeps each hard-linked adapter and optimizer immutable."""
    target = latest.with_name(f"state-{step:04d}.safetensors")
    if not target.exists():
        target.hardlink_to(latest)
    elif not target.samefile(latest):
        raise ValueError(f"Refusing to overwrite a different snapshot for step {step}")


def schedule(count, args):
    rng = random.Random(args.seed)
    pool = []
    size = args.batch_size // args.rollouts
    for step in range(1, args.steps + 1):
        while len(pool) < size:
            pool.extend(rng.sample(range(count), count))
        yield step, pool[:size]
        del pool[:size]


async def train(args, prompts, tokenizer, judge, plan, *, on_step=None):
    with training_run(
        args,
        "rl",
        backend="mlx",
        character=plan["character"],
        reward_version=plan.get("reward", {}).get("version", "v1"),
    ) as run:
        await _train(args, prompts, tokenizer, judge, plan, run, on_step)


async def _train(args, prompts, tokenizer, judge, plan, run, on_step=None):
    mx.set_cache_limit(512 * 2**20)
    mx.random.seed(args.seed)
    policy, reference = models(args)
    optimizer = optim.AdamW(args.learning_rate, weight_decay=0, bias_correction=True)
    latest = args.output / "latest.safetensors"
    master = tree_map(lambda p: p.astype(mx.float32), policy.trainable_parameters())
    if latest.exists():
        # Safetensors omits empty dictionaries for frozen modules. Restore into
        # the live trees so optimizer parameters still line up with gradients.
        state = mx.load(str(latest))
        master = tree_map_with_path(lambda key, _: state[f"master.{key}"], master)
        optimizer.init(master)
        optimizer.state = tree_map_with_path(
            lambda key, _: state[f"optimizer.{key}"], optimizer.state
        )
        del state
        policy.update(tree_map(lambda p: p.astype(mx.bfloat16), master))
    completed = optimizer.step.item()
    snapshots = set(plan.get("reward", {}).get("snapshots", []))
    if completed in snapshots and completed:
        preserve_state(latest, completed)
    for step, indices in schedule(len(prompts), args):
        if step <= completed:
            continue
        path = args.output / f"step-{step:04d}.json"
        batch = await collect(path, policy, tokenizer, prompts, indices, judge, plan, args, step)
        mx.random.seed(args.seed + step)
        grads, metrics = gradients(policy, reference, batch, args)
        lr = args.learning_rate * lr_factor(step, args.steps)
        optimizer.learning_rate = lr
        master = optimizer.apply_gradients(grads, master)
        policy.update(tree_map(lambda p: p.astype(mx.bfloat16), master))
        mx.eval(policy.trainable_parameters(), master, optimizer.state)
        tmp = latest.with_suffix(".tmp.safetensors")
        mx.save_safetensors(
            str(tmp), dict(tree_flatten({"master": master, "optimizer": optimizer.state}))
        )
        tmp.replace(latest)
        if step in snapshots:
            preserve_state(latest, step)
        report = rl_metrics(batch, {**metrics, "lr": lr})
        run.log(report)
        if on_step is not None:
            on_step(report)

    dest = args.output / f"step-{args.steps}"
    if not dest.exists():
        policy.eval()
        merge_lora(policy)
        with TemporaryDirectory(dir=args.output) as folder:
            tmp = Path(folder) / "merged"
            export(policy, args.model, tmp, {**plan, "step": args.steps})
            tmp.rename(dest)
    print(f"Merged RL checkpoint at {dest}")
