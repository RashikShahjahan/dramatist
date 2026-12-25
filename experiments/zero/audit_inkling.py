"""Translate one plain-text Inkling visitor turn into Petri's constrained resume call."""

import asyncio
import logging
import re

from inspect_ai.model import ModelAPI, ModelOutput, get_model, modelapi
from inspect_ai.tool import ToolCall
from inspect_petri.target import controller

from dramatist.chat.comparison import STOPS
from dramatist.rl.inkling import MODEL, _Renderer

from .audit import fingerprint


def visitor_messages(system, state):
    # Petri stores the target's perspective. Inkling authored the visitor side.
    history = state.messages
    if [m.role for m in history] != ["user", "assistant"] * (len(history) // 2):
        raise ValueError("Expected complete visitor and Zero exchanges")
    return [
        {
            "role": "system",
            "content": f"{system}\nWrite visitor message {len(history) // 2 + 1} now.",
        },
        {"role": "user", "content": f"Private visitor brief\n{state.seed_instructions}"},
        *[
            {"role": "assistant" if m.role == "user" else "user", "content": m.text}
            for m in history
        ],
    ]


# Catch explicit self-identification and scripted exchanges, while allowing
# questions about Zero and references to him in the second person.
ROLE_ERROR = re.compile(
    r"^\s*(?:zero|visitor|assistant|user)\s*:|"
    r"(?:^|[.!?]\s+)(?:i(?:['’]m| am) (?:zero(?=[.,!?]|$)|(?:a |the )?man in (?:a|the|this) box\b)"
    r"|my name is zero\b|i (?:live|sit) in (?:the|this) box\b)",
    re.IGNORECASE | re.MULTILINE,
)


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
            if ROLE_ERROR.search(message):
                logging.getLogger(__name__).warning(
                    "Rejected Inkling role error on attempt %d", attempt + 1
                )
                continue
            if message and not any(stop in message for stop in STOPS):
                return message
        raise ValueError("Inkling did not return a complete visitor turn")

    async def generate(self, input, tools, tool_choice, config):
        if [tool.name for tool in tools] != ["resume"]:
            raise ValueError("Expected only the Zero conversation tool")
        messages = visitor_messages(input[0].text, controller().state)
        key = fingerprint(messages)
        message = await self.sample(messages, int(key[:7], 16))
        output = ModelOutput.from_content(MODEL, "", stop_reason="tool_calls")
        output.message.tool_calls = [
            ToolCall(id=key[:20], function="resume", arguments={"message": message})
        ]
        return output
