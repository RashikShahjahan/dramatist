"""Run a character's Pydantic AI agent with a fresh memory prompt on every turn."""

from dataclasses import dataclass

from pydantic_ai import Agent
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pydantic_core import to_json

from dramatist.common.endpoints import MISTRAL_5, ROUTER

from .character import Turn


@dataclass(frozen=True)
class CharacterContext:
    """Private dependencies for tools. Only state persists between completed turns."""

    turn: Turn
    state: dict


def teacher_model(teacher):
    key = teacher.headers.get("Authorization", "").removeprefix("Bearer ") or None
    if teacher.url == ROUTER:
        provider = OpenRouterProvider(api_key=key, http_client=teacher.client)
        reasoning = (
            {"effort": "low", "exclude": True} if teacher.model in MISTRAL_5 else {"enabled": False}
        )
        return OpenRouterModel(
            teacher.model, provider=provider, settings={"openrouter_reasoning": reasoning}
        )
    provider = OpenAICompatibleProvider(
        "dramatist", base_url=teacher.url, api_key=key, http_client=teacher.client
    )
    return OpenAIChatModel(
        teacher.model,
        provider=provider,
        profile={"openai_chat_supports_max_completion_tokens": False},
    )


async def act(agent: Agent, model, turn, history, state, sampling):
    # Rebuild history from public pairs. Old system prompts, tool results and private
    # provider messages must never become the next turn's history or SFT targets.
    previous = []
    for message in history[:-1]:
        text = message["content"]
        if message["role"] == "user":
            previous.append(ModelRequest(parts=[UserPromptPart(text)]))
        else:
            previous.append(ModelResponse(parts=[TextPart(text)]))
    result = await agent.run(
        turn.message,
        model=model,
        model_settings=sampling,
        instructions=turn.system_prompt,
        deps=CharacterContext(turn, state),
        message_history=previous,
    )
    if result.response.finish_reason in {"length", "content_filter", "error"}:
        raise ValueError(f"Incomplete agent response ({result.response.finish_reason})")
    output = result.output
    if isinstance(output, str):
        return output.strip()
    if output is None:
        raise ValueError("Expected a public action or reply from the agent")
    return to_json(output).decode()
