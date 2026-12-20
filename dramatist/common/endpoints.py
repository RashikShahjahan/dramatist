"""Chat completions shared by generation and evaluation."""

import asyncio
import os

import httpx2 as httpx

ROUTER = "https://openrouter.ai/api/v1"
MISTRAL_5 = {"mistralai/mistral-5-nano", "mistralai/mistral-5-flash"}


class Endpoint:
    def __init__(self, client, url, model, role):
        self.client, self.url, self.model = client, url.rstrip("/"), model
        key_name = role.upper() + "_API_KEY"
        key = os.environ.get(key_name)
        if self.url == ROUTER:
            key = key or os.environ.get("OPENROUTER_API_KEY")
            if not key:
                raise ValueError(f"Set OPENROUTER_API_KEY or {key_name} for {model}")
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}

    async def complete(
        self,
        messages,
        *,
        max_tokens,
        temperature=None,
        parse_json=None,
        json_schema=None,
        retry_max_tokens=None,
    ):
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if self.url == ROUTER:
            if self.model in MISTRAL_5:
                # Both endpoints require reasoning. Keep it out of the dialogue.
                body["reasoning"] = {"effort": "low", "exclude": True}
            else:
                body["reasoning"] = {"enabled": False}
        if parse_json:
            body["response_format"] = {"type": "json_object"}
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": json_schema}
            if self.url == ROUTER:
                body["provider"] = {"require_parameters": True}
        for attempt in range(3):
            try:
                response = await self.client.post(
                    self.url + "/chat/completions", headers=self.headers, json=body
                )
                response.raise_for_status()
                choice = response.json()["choices"][0]
                if choice.get("finish_reason") == "length":
                    if retry_max_tokens is not None:
                        body["max_tokens"] = min(2 * body["max_tokens"], retry_max_tokens)
                    raise ValueError(f"Truncated output from {self.model}")
                text = choice["message"]["content"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Empty output from {self.model}")
                if parse_json:
                    return parse_json(text)
                return self.validate(text.strip())
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in (408, 429) and exc.response.status_code < 500:
                    raise
                if attempt == 2:
                    raise
            except (httpx.TransportError, ValueError, KeyError, TypeError, IndexError):
                if attempt == 2:
                    raise
            await asyncio.sleep(2**attempt)

    @staticmethod
    def validate(text):
        if "<|im_start|>" in text or "<|im_end|>" in text:
            raise ValueError("ChatML delimiter in generated message")
        return text
