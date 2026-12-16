"""Post-block residuals in Olmicro's own coordinates, before the final norm."""

from contextlib import ExitStack, contextmanager
from functools import partial

import mlx.core as mx
import numpy as np
import torch
from mlx_lm.generate import BatchGenerator
from transformer_lens import HookedRootModule
from transformer_lens.hook_points import HookPoint

from dramatist.models.olmicro.inference import sampler
from dramatist.models.olmicro.model import load

from .run import MAX_TOKENS, TEMPERATURE


def open_model(path):
    model = load(path)
    model.eval()
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    return model


def prompt_ids(tokenizer, question, system=""):
    """Use the training ChatML boundaries even for the base without a template."""
    ids = []
    for role, content in (("system", system), ("user", question), ("assistant", "")):
        if role == "system" and not content:
            continue
        ids.extend(tokenizer.encode(f"<|im_start|>{role}\n", add_special_tokens=False).ids)
        if role != "assistant":
            ids.extend(tokenizer.encode(content, add_special_tokens=False).ids)
            ids.append(tokenizer.token_to_id("<|im_end|>"))
            ids.extend(tokenizer.encode("\n", add_special_tokens=False).ids)
    return ids


class ResidualBlock(torch.nn.Module):
    """Expose an MLX block output to a standard TransformerLens tensor hook."""

    def __init__(self, block):
        super().__init__()
        self.block = block
        self.hook_resid_post = HookPoint()

    def forward(self, x, cache=None):
        residual = self.block(x, cache)
        # CPU tensors synchronize MLX and PyTorch before either reads the result.
        # NumPy has no native BF16, so transfer its bits through uint16.
        bf16 = residual.dtype == mx.bfloat16
        raw = residual.view(mx.uint16) if bf16 else residual
        tensor = torch.from_numpy(np.array(raw))
        if bf16:
            tensor = tensor.view(torch.bfloat16)
        result = self.hook_resid_post(tensor)
        if bf16:
            return mx.array(result.view(torch.uint16).numpy()).view(mx.bfloat16)
        return mx.array(result.numpy())


class OlmicroLens(HookedRootModule):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.blocks = torch.nn.ModuleList(ResidualBlock(block) for block in model.layers)
        self.setup()

    @contextmanager
    def attach(self, layers):
        with ExitStack() as stack:
            for i in layers:
                stack.callback(self.model.layers.__setitem__, i, self.model.layers[i])
                self.model.layers[i] = self.blocks[i]
            yield

    def forward(self, tokens):
        return self.model(tokens)


def measure(model, prefix, response):
    if not response or len(prefix) + len(response) > model.args.max_position_embeddings:
        raise ValueError("Expected a nonempty response within the model context")
    lens = OlmicroLens(model)
    with lens.attach(range(len(model.layers))):
        _, cache = lens.run_with_cache(
            mx.array([prefix + response]), pos_slice=slice(len(prefix), None)
        )
    means = [
        mx.array(cache[block.hook_resid_post.name][0].float().numpy()).mean(axis=0)
        for block in lens.blocks
    ]
    return np.asarray(mx.stack(means))


def add_vector(residual, hook, *, vector):
    return residual + vector.to(residual)


@contextmanager
def steering(model, additions):
    if not additions:
        yield
        return
    lens = OlmicroLens(model)
    hooks = [
        (lens.blocks[i].hook_resid_post.name, partial(add_vector, vector=torch.tensor(np.array(v))))
        for i, v in additions.items()
    ]
    with lens.attach(additions), lens.hooks(fwd_hooks=hooks):
        yield


def generate(model, tokenizer, questions, seed, *, additions=None, system=""):
    """One independent sampling stream per question, shared across conditions."""
    stops = [tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|im_start|>", "<|endoftext|>")]
    prompts = [prompt_ids(tokenizer, q, system) for q in questions]
    if max(map(len, prompts)) + MAX_TOKENS > model.args.max_position_embeddings:
        raise ValueError("Prompt too long for 100 new tokens")
    with steering(model, additions):
        generator = BatchGenerator(
            model,
            prefill_batch_size=1,
            completion_batch_size=16,
            max_tokens=MAX_TOKENS,
            stop_tokens=[[t] for t in stops],
        )
        try:
            uids = generator.insert(
                prompts, samplers=[sampler(seed + i, TEMPERATURE, 0) for i in range(len(prompts))]
            )
            outputs = {uid: [] for uid in uids}
            finished = 0
            while finished < len(prompts):
                _, responses = generator.next()
                for r in responses:
                    if r.finish_reason != "stop":
                        outputs[r.uid].append(r.token)
                    if r.finish_reason:
                        finished += 1
        finally:
            generator.close()
    return [
        {"question": q, "ids": outputs[uid], "response": tokenizer.decode(outputs[uid])}
        for q, uid in zip(questions, uids, strict=True)
    ]
