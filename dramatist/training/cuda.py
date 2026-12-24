"""Full-parameter and LoRA SFT on CUDA."""

import math
import random
import sys
import time

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn.functional import cross_entropy
from torch.utils.checkpoint import checkpoint

from . import cuda_lora, recovery
from .checkpoint import write_metadata
from .dataset import groups_for_pack
from .reference import model_reference, verify_reference
from .schedule import lr_factor
from .tracking import sft_metrics, training_run


def load_model(source, size):
    from transformers import AutoModelForCausalLM

    verify_reference(source, size)
    model = AutoModelForCausalLM.from_pretrained(
        source,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    if not sys.modules[type(model).__module__].is_fast_path_available:
        raise RuntimeError("Olmicro requires flash-linear-attention for GPU training")
    return model.cuda().requires_grad_(True)


def group_loss(model, length, windows, chunk_size=2048):
    # Causal layers cannot see right padding. Each window has its own recurrent state.
    x = np.zeros((len(windows), length), dtype=np.int32)
    indices, targets = [], []
    for row, (ids, pos) in enumerate(windows):
        x[row, : len(ids) - 1] = ids[:-1]
        indices.append(pos + row * length)
        targets.append(ids[pos + 1])
    device = model.lm_head.weight.device
    inputs = torch.as_tensor(x, device=device)
    positions = torch.as_tensor(np.concatenate(indices), device=device)
    labels = torch.as_tensor(np.concatenate(targets), dtype=torch.long, device=device)
    h = model.model(input_ids=inputs, use_cache=False).last_hidden_state
    states = h.flatten(0, 1).index_select(0, positions)

    def project(hidden, gold):
        return cross_entropy(model.lm_head(hidden).float(), gold, reduction="sum")

    # Only project assistant targets. Bound the retained 100k-way logits.
    if len(labels) <= chunk_size:
        return project(states, labels)
    loss = 0
    for hidden, gold in zip(states.split(chunk_size), labels.split(chunk_size), strict=True):
        if torch.is_grad_enabled():
            loss = loss + checkpoint(project, hidden, gold, use_reentrant=False)
        else:
            loss = loss + project(hidden, gold)
    return loss


def microbatches(args, batch):
    # Preserve one packed sequence per device for the original blog recipe.
    # Independent rows can require more than one forward pass when padding is costly.
    if args.lora and args.micro_tokens == args.max_length:
        for pack in batch:
            yield from groups_for_pack(pack, args.micro_tokens)
    else:
        yield from groups_for_pack([w for pack in batch for w in pack], args.micro_tokens)


@torch.no_grad()
def evaluate(model, windows, budget):
    training = model.training
    model.eval()
    try:
        loss = sum(group_loss(model, n, g) for n, g in groups_for_pack(windows, budget))
        mean = loss.item() / sum(len(pos) for _, pos in windows)
        if not math.isfinite(mean):
            raise FloatingPointError("Nonfinite validation loss")
        return mean
    finally:
        model.train(training)


def check_validation(model, args, valid, *, full):
    sample = valid[: args.check_windows]
    quick = evaluate(model, sample, args.micro_tokens)
    confirmed = None
    if full:
        confirmed = (
            quick if len(sample) == len(valid) else evaluate(model, valid, args.micro_tokens)
        )
    return quick, confirmed


def train(args, source, packs, valid, commit, *, trial_steps=None, best_loss=math.inf):
    method = "lora_sft" if args.lora else "full_sft"
    with training_run(args, "sft", backend="cuda", method=method, trial_steps=trial_steps) as run:
        return _train(args, source, packs, valid, commit, trial_steps, best_loss, run)


def _train(args, source, packs, valid, commit, trial_steps, best_loss, run, *, retain_trial=False):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    base, revision = model_reference(args.size)
    model = load_model(source, args.size)
    details = {}
    if args.lora:
        cuda_lora.attach(model)
        details = {
            "rank": cuda_lora.RANK,
            "alpha": cuda_lora.ALPHA,
            "dropout": cuda_lora.DROPOUT,
            "targets": cuda_lora.TARGETS,
            "merged": True,
        }
    elif args.size in ("810m", "1.4b", "2.7b"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    weights = [p for p in model.parameters() if p.requires_grad]
    master = [p.detach().to(torch.float32, copy=True) for p in weights]
    optimizer = torch.optim.AdamW(master, weight_decay=0, fused=True)
    count = sum(p.numel() for p in weights)
    total = args.epochs * math.ceil(len(packs) / args.batch_size)
    total = min(total, args.max_steps or total)
    interval = getattr(args, "check_every", 0)
    step, checks = 0, []
    if getattr(args, "resume", False):
        step = recovery.restore(args, weights, master, optimizer)
    steps_per_epoch = math.ceil(len(packs) / args.batch_size)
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
        # Reproduce the original in-place shuffles, skipping completed updates.
        completed = step - (epoch - 1) * steps_per_epoch
        if completed >= steps_per_epoch:
            continue
        model.train()
        for start in range(completed * args.batch_size, len(packs), args.batch_size):
            started = time.perf_counter()
            batch = packs[start : start + args.batch_size]
            windows = [w for pack in batch for w in pack]
            tokens = sum(len(pos) for _, pos in windows)
            loss = 0
            optimizer.zero_grad(set_to_none=True)
            for length, group in microbatches(args, batch):
                value = group_loss(model, length, group)
                value.backward()
                loss = loss + value.detach()
                for fp32, param in zip(master, weights, strict=True):
                    if fp32.grad is None:
                        fp32.grad = param.grad.float()
                    else:
                        fp32.grad.add_(param.grad)
                    param.grad = None
            step += 1
            lr = args.learning_rate * lr_factor(step, total)
            optimizer.param_groups[0]["lr"] = lr
            torch._foreach_div_([p.grad for p in master], tokens)
            norm = torch.nn.utils.get_total_norm([p.grad for p in master])
            if not torch.isfinite(loss + norm).item():
                raise FloatingPointError(f"Nonfinite loss or gradients at step {step}")
            optimizer.step()
            with torch.no_grad():
                torch._foreach_copy_(weights, master)
            mean = loss.item() / tokens
            rate = sum(len(ids) for ids, _ in windows) / (time.perf_counter() - started)
            metrics = sft_metrics(
                step, epoch, mean, tokens, lr, rate, torch.cuda.max_memory_allocated()
            )
            metrics["train/grad_norm"] = norm.item()
            complete = start + len(batch) == len(packs)
            boundary = step == total or complete
            checkpoint = interval and step % interval == 0
            trial_end = step == trial_steps
            val_loss = None
            if trial_end or (valid and interval and (checkpoint or boundary)):
                quick, val_loss = check_validation(
                    model, args, valid, full=complete and not trial_end
                )
                metrics["validation/sample_loss"] = quick
                if trial_steps:
                    checks.append({"step": step, "sample_loss": quick, "validation_loss": val_loss})
            elif valid and complete:
                val_loss = evaluate(model, valid, args.micro_tokens)
            if val_loss is not None:
                metrics["validation/loss"] = val_loss
            run.log(metrics)

            if trial_end and retain_trial:
                break
            if trial_end:
                # Retain only the leading trial on the original cosine schedule.
                if quick < best_loss:
                    from copy import copy

                    winner = copy(args)
                    winner.output = args.output.parent / "best"
                    winner.output.mkdir(exist_ok=True)
                    recovery.save(winner, master, optimizer, step)
                return checks
            if boundary:
                break
            if checkpoint:
                if not trial_steps:
                    recovery.save(args, master, optimizer, step)
                commit()

        model.eval()
        dest = args.output / (f"epoch-{epoch}" if complete else f"step-{step}")
        dest.mkdir()
        state = cuda_lora.merged_state(model) if args.lora else model.state_dict()
        save_file(state, dest / "model.safetensors", metadata={"format": "pt"})
        del state
        write_metadata(
            source,
            dest,
            {
                **vars(args),
                "epoch": epoch,
                "step": step,
                "validation_loss": val_loss,
                "method": "lora_sft" if args.lora else "full_sft",
                **details,
                "backend": "cuda",
                "trainable_parameters": count,
                "base": base,
                "revision": revision,
            },
        )
        if interval and step < total:
            recovery.save(args, master, optimizer, step)
        commit()
        if step == trial_steps:
            return checks
        if step == total:
            break
