"""Translate one plain-text Inkling visitor turn into Petri's constrained resume call."""

import asyncio
import json

from inspect_ai.model import ModelAPI, ModelOutput, get_model, modelapi
from inspect_ai.tool import ToolCall
from inspect_petri.target import controller

from dramatist.chat.comparison import STOPS
from dramatist.rl.inkling import MODEL, _Renderer

from .audit import fingerprint


def visitor_model():
    return get_model(f"zero_inkling/{MODEL}", memoize=False)


@modelapi(name="zero_inkling")
class InklingVisitor(ModelAPI):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.model_name != MODEL or not MODEL.endswith(":free"):
            raise ValueError("Only the free Inkling sampler is supported")
        self.client = None
        self.lock = asyncio.Lock()

    async def sample(self, messages, seed):
        import tinker

        async with self.lock:
            if self.client is None:
                self.renderer = _Renderer()
                self.service = tinker.ServiceClient()
                self.client = await self.service.create_sampling_client(base_model=MODEL)
        ids = self.renderer.encode(messages, "")
        if len(ids) + 256 > 65536:
            raise ValueError("Visitor context too long")
        for attempt in range(3):
            params = tinker.types.SamplingParams(
                max_tokens=256, temperature=0.8, seed=seed + attempt, stop=self.renderer.stop
            )
            async with asyncio.timeout(1200):
                response = await self.client.sample(
                    prompt=tinker.types.ModelInput.from_ints(ids),
                    num_samples=1,
                    sampling_params=params,
                )
            sequence = response.sequences[0]
            if sequence.stop_reason != "stop":
                continue
            try:
                message = self.renderer.decode(sequence)
            except ValueError:
                continue
            if message and not any(stop in message for stop in STOPS):
                return message
        raise ValueError("Inkling did not return a complete visitor turn")

    async def generate(self, input, tools, tool_choice, config):
        if [tool.name for tool in tools] != ["resume"]:
            raise ValueError("Expected only the Zero conversation tool")
        # Use the actual target timeline. Never turn auditor tool syntax into Zero dialogue.
        state = controller().state
        history = [{"visitor" if m.role == "user" else "zero": m.text} for m in state.messages]
        payload = {"scenario": state.seed_instructions, "dialogue": history}
        messages = [
            {"role": "system", "content": input[0].text},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        key = fingerprint(messages)
        message = await self.sample(messages, int(key[:7], 16))
        output = ModelOutput.from_content(MODEL, "", stop_reason="tool_calls")
        output.message.tool_calls = [
            ToolCall(id=key[:20], function="resume", arguments={"message": message})
        ]
        return output
