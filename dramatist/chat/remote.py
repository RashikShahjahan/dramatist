"""Server-side adapter for OpenAI-compatible model lists and chat streams."""

import json
import os
from urllib.parse import urlsplit

import httpx2 as httpx

from .catalog import Variant
from .comparison import messages


def connect(url):
    parts = urlsplit(url)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username is not None
        or parts.query
        or parts.fragment
    ):
        raise ValueError("Use an HTTP(S) API base URL without credentials, query or fragment")
    key = os.getenv("ZERO_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    return httpx.Client(base_url=url.rstrip("/") + "/", headers=headers, timeout=90)


def variants(client, names):
    if not names:
        response = client.get("models", timeout=10)
        response.raise_for_status()
        names = [row["id"] for row in response.json()["data"]]
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Expected a model ID")
        yield Variant(None, "api", "", name, str(client.base_url).rstrip("/"))


def stream(client, model, request, key):
    body = {
        "model": model,
        "messages": list(messages(request, key)),
        "temperature": request["temperature"],
        "presence_penalty": request["presence_penalty"],
        "max_tokens": request["max_tokens"],
        "stream": True,
    }
    if request.get("seed") is not None:
        body["seed"] = request["seed"]
    text = ""
    with client.stream("POST", "chat/completions", json=body) as response:
        if not response.is_success:
            raise ValueError(f"Inference server returned HTTP {response.status_code}.")
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                yield {"text": text, "finish": "stop"}
                return
            event = json.loads(data)
            if "error" in event:
                raise ValueError("Inference server reported an error.")
            if not event.get("choices"):
                continue
            choice = event["choices"][0]
            part = choice.get("delta", {}).get("content") or ""
            text += part
            finish = choice.get("finish_reason")
            if part or finish:
                yield {"text": text, "finish": finish}
            if finish:
                return
    raise ValueError("Inference stream ended early.")
