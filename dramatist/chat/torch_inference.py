"""One set of immutable Olmicro weights per variant, fresh caches per request."""

from tokenizers import Tokenizer

from .comparison import STOPS, local_updates, selection, snapshots
from .zero import EXPORTS, verify


class TorchCheckpoint:
    def __init__(self, path, spec, device="cuda"):
        import torch
        from transformers import AutoModelForCausalLM

        # The custom Transformers loader executes two files from this directory.
        for name, digest in spec.hashes().items():
            verify(path / name, digest)
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.stops = {self.tokenizer.token_to_id(token) for token in STOPS}
        if None in self.stops:
            raise ValueError("Missing Olmicro stop tokens")
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=True,
                use_safetensors=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .eval()
            .to(device)
        )

    def reply(self, text, seed, request):
        prompt = self.tokenizer.encode(text, add_special_tokens=False).ids
        limit = request["max_tokens"]
        if len(prompt) + limit > min(8192, self.model.config.max_position_embeddings):
            raise ValueError("Modal context limit reached. Start a new chat or shorten the prompt.")
        yield from snapshots(self.tokens(prompt, seed, request), self.tokenizer, self.stops, limit)

    def tokens(self, prompt, seed, request):
        import torch

        device = self.model.device
        rng = torch.Generator(device=device).manual_seed(seed)
        inputs = torch.tensor([prompt], device=device)
        cache = penalty = None
        temperature = request["temperature"]
        for _ in range(request["max_tokens"]):
            with torch.inference_mode():
                out = self.model(
                    input_ids=inputs, use_cache=True, past_key_values=cache, logits_to_keep=1
                )
                cache = out.past_key_values
                logits = out.logits[0, -1].float()
                if penalty is not None:
                    logits = logits - penalty
                if temperature:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    token = torch.multinomial(probs, 1, generator=rng)
                else:
                    token = logits.argmax(keepdim=True)
                if request["presence_penalty"]:
                    if penalty is None:
                        penalty = torch.zeros_like(logits)
                    penalty[token] = request["presence_penalty"]
                inputs = token.reshape(1, 1)
            yield token.item()


def generate_updates(request, root, models):
    selected = selection(request, EXPORTS)
    for name in selected:
        if name not in models:
            models[name] = TorchCheckpoint(root / name, EXPORTS[name])
    yield from local_updates(models, request, selected)
