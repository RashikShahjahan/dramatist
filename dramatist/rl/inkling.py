"""Native Tinker reward judge, pinned to the free Inkling sampler."""

import asyncio
import hashlib
import json
import re
import time
from pathlib import Path

from . import rewards, zero_group

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
URL = "tinker://sampling"
ATTEMPTS = 6


def _label_group(messages):
    """Change only the output format and label the existing shuffled positions."""
    system, user = messages
    payload = json.loads(user["content"])
    payload["candidates"] = dict(zip("ABCD", payload["candidates"], strict=True))
    rubric = system["content"].split("\nReturn exactly one JSON object", 1)[0]
    instruction = (
        '\nCompare all four alternatives. Return only {"A":a,"B":b,"C":c,"D":d}. '
        "Replace each lowercase placeholder with an integer from 0 through 10. "
        "Include each candidate once, even when several have the same score."
    )
    return [
        dict(system, content=rubric + instruction),
        dict(user, content=json.dumps(payload, ensure_ascii=False)),
    ]


def _label_scores(text):
    pairs = json.loads(text, object_pairs_hook=lambda items: items)
    if not text.lstrip().startswith("{") or len(pairs) != zero_group.SIZE:
        raise ValueError("Expected exactly four labelled scores")
    scores = dict(pairs)
    if set(scores) != set("ABCD"):
        raise ValueError("Expected one score per candidate")
    return zero_group.validate([scores[key] for key in "ABCD"])


class _Renderer:
    """Get the direct-answer header and stop tokens from the installed chat template."""

    def __init__(self):
        from tml_renderers import chat, renderers
        from tml_renderers.tinker import token_spans_to_tinker_model_input

        self.chat = chat.OpenAIMessage.from_openai_chat_dicts
        self.pack = token_spans_to_tinker_model_input
        self.render = renderers.Inkling2(effort=0.0)
        self.tok = self.render.tokenizer
        probe = [{"role": "user", "content": "ping"}]
        answer = '{"score":7}'
        prefix = self._tokens(probe)
        full = self.chat([*probe, {"role": "assistant", "content": answer}])
        spans = self.render.render_for_sft(full)[0].input_token_spans
        ids = self.pack(spans).to_ints()
        content = self.tok.encode_ordinary(answer)
        end = len(ids) - 2 - len(content)
        if ids[: len(prefix)] != prefix or ids[end:-2] != content or end <= len(prefix):
            raise ValueError("Unexpected Inkling chat template")
        self.header = ids[len(prefix) : end]
        self.stop = ids[-2:]

    def _tokens(self, messages):
        spans, _ = self.render.render_for_completion(self.chat(messages))
        return self.pack(spans).to_ints()

    def encode(self, messages, prefix):
        return self._tokens(messages) + self.header + self.tok.encode_ordinary(prefix)

    def decode(self, sequence):
        tokens = list(sequence.tokens)
        while tokens and tokens[-1] in self.stop:
            tokens.pop()
        if not tokens or any(self.tok.is_special_token(token) for token in tokens):
            raise ValueError("Invalid Inkling completion")
        return self.tok.decode(tokens).strip()


class InklingJudge:
    """Compatible with rewards.score. No HTTP judge or paid model fallback."""

    model = MODEL
    url = URL

    def __init__(self, log_path: Path, concurrency=8):
        if concurrency < 1:
            raise ValueError("Expected positive concurrency")
        self.log_path = Path(log_path)
        self.slots = asyncio.Semaphore(concurrency)
        self.client = None

    async def connect(self):
        if self.model != MODEL or not MODEL.endswith(":free"):
            raise ValueError("Only the free Inkling model is supported")
        try:
            import tinker

            self.renderer = _Renderer()
        except ImportError as exc:
            raise RuntimeError("Install Tinker and tml-renderers to use Inkling") from exc
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.types = tinker.types
        self.service = tinker.ServiceClient()
        self.client = await self.service.create_sampling_client(base_model=MODEL)
        return self

    async def complete(self, messages, *, max_tokens, temperature, parse_json, json_schema=None):
        if self.client is None:
            raise RuntimeError("Call await judge.connect() first")
        group = parse_json is zero_group.parse_scores and json_schema is None
        if not group and (
            parse_json is not rewards.parse_score or json_schema not in (None, rewards.SCHEMA)
        ):
            raise ValueError("Unsupported Inkling reward schema")
        messages = [dict(m) for m in messages]
        payload = json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode()
        seed = int(hashlib.sha256(payload).hexdigest()[:7], 16)
        prefix = '{"scores":[' if group else '{"score":'
        original = [dict(m) for m in messages]
        labelled = False
        for attempt in range(ATTEMPTS):
            if attempt == 1:
                messages[0]["content"] += (
                    '\nReturn only {"scores":[a,b,c,d]} with four integers from 0 through 10.'
                    if group
                    else "\nUse a single integer from 0 through 10 without a denominator or explanation."
                )
            if group and attempt == 2:
                # Repeating the same array prefix can consistently elicit three scores.
                messages = _label_group(original)
                prefix = '{"A":'
                labelled = True
            if attempt == 4 and not group:
                prefix = ""
                messages[0]["content"] += (
                    "\nFor this retry return only the integer as digits. "
                    "The caller will wrap it in the score JSON object."
                )
            ids = self.renderer.encode(messages, prefix)
            params = self.types.SamplingParams(
                max_tokens=max_tokens,
                temperature=min(0.15 * attempt, 0.8) if attempt else temperature,
                stop=self.renderer.stop,
                seed=seed + attempt,
            )
            log = {
                "model": MODEL,
                "task": "group_diversity" if group else "character_reward",
                "attempt": attempt,
                "prompt": len(ids),
                "output": 0,
                "valid": False,
                "seed": seed + attempt,
            }
            if group:
                log["format"] = "labelled" if labelled else "array"
            start = time.monotonic()
            try:
                async with self.slots:
                    start = time.monotonic()
                    async with asyncio.timeout(1200):
                        response = await self.client.sample(
                            prompt=self.types.ModelInput.from_ints(ids),
                            num_samples=1,
                            sampling_params=params,
                        )
                sequence = response.sequences[0]
                log.update(output=len(sequence.tokens), stop=sequence.stop_reason)
                if sequence.stop_reason != "stop":
                    raise ValueError("Incomplete Inkling score")
                text = self.renderer.decode(sequence)
                if not prefix and re.fullmatch(r"10|[0-9]", text):
                    text = '{"score":' + text + "}"
                if not group and not re.fullmatch(
                    r'\{\s*"score"\s*:\s*(?:10|[0-9])\s*\}', prefix + text
                ):
                    raise ValueError("Invalid Inkling score")
                score = _label_scores(prefix + text) if labelled else parse_json(prefix + text)
                log["valid"] = True
                return score
            except Exception as exc:
                log["error"] = type(exc).__name__
                if getattr(exc, "status_code", None) in (400, 401, 402, 403, 404, 422):
                    raise
                if attempt + 1 == ATTEMPTS:
                    raise RuntimeError("No valid Inkling score after retries") from exc
            finally:
                log["seconds"] = round(time.monotonic() - start, 3)
                with self.log_path.open("a") as stream:
                    print(json.dumps(log), file=stream)
            if log["output"] == 0:
                await asyncio.sleep(2**attempt)
