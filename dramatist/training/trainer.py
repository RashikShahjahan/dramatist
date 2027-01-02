import json
import math
import random
import time

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten, tree_map

from dramatist.models.olmicro import model as olmicro

from .checkpoint import export
from .loss import groups_for_pack, pack_loss
from .optimizer import lr_factor, make_update
from .reference import BASE, REVISION, model_reference
from .tracking import sft_metrics, training_run

__all__ = ["BASE", "REVISION", "prepare_model", "train"]


def prepare_model(model, dtype=mx.bfloat16):
    """Enable full-parameter SFT, including the embedding and output tables."""
    model.unfreeze()
    model.set_dtype(dtype)
    model.train()


def train_step(model, loss_grad, batch, master, update, state, step, lr):
    """One complete MLX update shared by production and the benchmark."""
    tokens = sum(len(pos) for pack in batch for _, pos in pack)
    grads, loss = None, 0.0
    for pack in batch:
        value, grad = loss_grad(model, pack)
        loss = loss + value
        if grads is None:
            grads = tree_map(lambda g: g.astype(mx.float32), grad)
        else:
            grads = tree_map(lambda acc, g: acc + g, grads, grad)
        mx.eval(loss, grads)
        del grad
    mean = loss.item() / tokens
    finite = mx.stack([mx.isfinite(g).all() for _, g in tree_flatten(grads)])
    if not math.isfinite(mean) or not finite.all().item():
        raise FloatingPointError(f"Nonfinite loss or gradients at step {step}")
    master, weights = update(master, grads, mx.array(tokens), mx.array(lr))
    model.update(weights)
    mx.eval(weights, master, state)
    del grads
    return master, mean, tokens


def train(args, source, packs, valid, *, loss_fn=pack_loss):
    with training_run(args, "sft", backend="mlx", method="full_sft") as run:
        return _train(args, source, packs, valid, run, loss_fn)


def _train(args, source, packs, valid, run, loss_fn):
    # Avoid holding on to large freed buffers between variable-length packs.
    mx.set_cache_limit(512 * 2**20)
    mx.random.seed(args.seed)
    rng = random.Random(args.seed)
    base, revision = (str(args.model), None) if args.model else model_reference(args.size)
    model = olmicro.load(source)
    prepare_model(model)
    # Keep FP32 master weights and Adam moments so small BF16 updates accumulate.
    master = tree_map(lambda p: p.astype(mx.float32), model.trainable_parameters())
    count = sum(p.size for _, p in tree_flatten(master))
    update, state = make_update(master)
    loss_grad = nn.value_and_grad(model, loss_fn)
    total = args.epochs * math.ceil(len(packs) / args.batch_size)
    if args.max_steps:
        total = min(total, args.max_steps)
    step = 0
    run.config.update(
        {
            "trainable_parameters": count,
            "total_steps": total,
            "base": base,
            "revision": revision,
        }
    )
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(packs)
        model.train()
        for start in range(0, len(packs), args.batch_size):
            started = time.perf_counter()
            batch = packs[start : start + args.batch_size]
            step += 1
            lr = args.learning_rate * lr_factor(step, total)
            master, mean, tokens = train_step(
                model, loss_grad, batch, master, update, state, step, lr
            )
            processed = sum(len(ids) for pack in batch for ids, _ in pack)
            elapsed = time.perf_counter() - started
            rate = processed / elapsed
            metrics = sft_metrics(step, epoch, mean, tokens, lr, rate, mx.get_peak_memory())
            metrics["train/step_seconds"] = elapsed
            metrics["train/targets_per_second"] = tokens / elapsed
            print(json.dumps(metrics), flush=True)
            if step == total or start + len(batch) == len(packs):
                break
            run.log(metrics)

        model.eval()
        val_loss = None
        if valid:
            val_loss = sum(
                loss_fn(model, group).item() for _, group in groups_for_pack(valid)
            ) / sum(len(w[1]) for w in valid)
            if not math.isfinite(val_loss):
                raise FloatingPointError(f"Nonfinite validation loss at step {step}")
            metrics["validation/loss"] = val_loss
            print(f"Validation loss: {val_loss:.8f}", flush=True)
        run.log(metrics)
        dest = args.output / (
            f"epoch-{epoch}" if start + len(batch) >= len(packs) else f"step-{step}"
        )
        export(
            model,
            source,
            dest,
            {
                **vars(args),
                "epoch": epoch,
                "step": step,
                "validation_loss": val_loss,
                "method": "full_sft",
                "trainable_parameters": count,
                "base": base,
                "revision": revision,
            },
        )
        if step == total:
            return dest, val_loss
