"""One's incremental, text-only ChatML experience. Boundaries precede sampling."""

import json
from dataclasses import dataclass, replace

from .browsing import Failure, Page

VERSION = 2
CONTEXT = 65536
OVERLAP = 16384
RECENT = 8192
RESERVE = 256
USER = "<|im_start|>user\n"
ASSISTANT = "<|im_start|>assistant\n"
END = "<|im_end|>"


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def content(value):
    # Includes Olmicro's FIM controls and non-special added redaction tokens.
    return compact(value).replace("<|", r"\u003c|").replace("|||", r"\u007c\u007c\u007c")


def project(trace, *, opening):
    if trace.version == 1:
        raise ValueError("Requires numbered destinations")
    view = trace.visible()
    menu = view.get("destinations", [])
    result = trace.events[-1].result if trace.events else None
    state = {}
    if opening:
        state["recent"] = view["recent"]
    if opening or isinstance(result, Page):
        state["page"] = view.get("page")
        state["links"] = [{k: d[k] for k in ("id", "label", "url")} for d in menu if "label" in d]
    elif isinstance(result, Failure):
        state["failure"] = result.model_dump()
    state["extra"] = [{"id": d["id"], "url": d["url"]} for d in menu if "label" not in d]
    state["warnings"] = [
        {k: d[k] for k in ("id", "failure_count", "last_error")}
        for d in menu
        if "failure_count" in d
    ]
    state["recalled"] = view["recalled"]
    state["mood"] = view["mood"]
    return state


def decode(update, previous=None):
    """Only page and links persist. Return the currently executable menu."""
    if update == {"omitted": True}:
        return None
    if "page" in update:
        page, links = update["page"], update["links"]
    elif previous is not None:
        page, links = previous["page"], previous["links"]
    else:
        raise ValueError("Missing full opening")
    warnings = {w["id"]: w for w in update["warnings"]}
    menu = [d | warnings.pop(d["id"], {}) for d in links + update["extra"]]
    if warnings or [d["id"] for d in menu] != list(range(1, len(menu) + 1)):
        raise ValueError("Invalid menu")
    return {
        "page": page,
        "links": links,
        "destinations": menu,
        "recalled": update["recalled"],
        "mood": update["mood"],
    }


@dataclass(frozen=True)
class Input:
    text: str
    ids: list[int]


class Codec:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        tokenizer.no_truncation()
        tokenizer.no_padding()
        self.reserved = set(tokenizer.get_added_tokens_decoder())
        self.end = tokenizer.token_to_id(END)
        if self.end is None or tokenizer.token_to_id("<|im_start|>") is None:
            raise ValueError("ChatML tokenizer required")
        self.line = self.encode("\n")
        self.head = self.encode(USER)
        self.tail = [self.end] + self.line + self.encode(ASSISTANT)

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def body(self, text):
        ids = self.encode(text)
        if self.reserved.intersection(ids):
            raise ValueError("Reserved ID in message body")
        return ids

    def input(self, text):
        return Input(USER + text + END + "\n" + ASSISTANT, self.head + self.body(text) + self.tail)

    def answer(self, decision):
        text = content(decision.model_dump(mode="json", exclude_none=True))
        ids = self.body(text) + [self.end] + self.line
        if len(ids) > RESERVE:
            raise ValueError("Decision exceeds output reserve")
        return Input(text + END + "\n", ids)


@dataclass(frozen=True)
class Pair:
    opening: str | None
    prompt: Input
    answer: Input
    key: str
    supervise: bool

    def __len__(self):
        return len(self.prompt.ids) + len(self.answer.ids)


class Window:
    """Retain each historical full view as it was, even if memory sources grow."""

    def __init__(self, codec, *, capacity=CONTEXT, overlap=OVERLAP):
        self.codec = codec
        self.capacity = capacity
        self.overlap = overlap
        self.pairs = []
        self.length = 0
        self.state = None
        self.pending = None
        self.number = 1

    def pack(self):
        ids, positions, spans = [], [], []
        for pair in self.pairs:
            ids.extend(pair.prompt.ids)
            start = len(ids) - 1
            ids.extend(pair.answer.ids)
            stop = len(ids) - len(self.codec.line) - 1
            if pair.supervise:
                positions.extend(range(start, stop))
                spans.append({"id": pair.key, "start": start, "stop": stop})
        return {
            "ids": ids,
            "positions": positions,
            "spans": spans,
            "length": len(ids),
            "number": self.number,
        }

    def _retain(self, available, opening):
        # Keep a recent, self-contained suffix. Only compact history after the
        # original window has been packed, never before its targets are scored.
        budget = min(self.overlap, available)
        recent = min(RECENT, budget)
        tail = best = 0
        kept = []
        for i in reversed(range(len(self.pairs))):
            pair = self.pairs[i]
            if tail >= recent or pair.opening is None:
                break
            anchor = self.codec.input(pair.opening)
            size = len(anchor.ids) + len(pair.answer.ids) + tail
            if size <= recent:
                best = size
                kept = [replace(pair, prompt=anchor), *self.pairs[i + 1 :]]
            tail += len(pair)

        # The omitted prefix carries decisions only. The first full snapshot
        # after it restores the exact page, menu, recall and mood at that step.
        omitted = self.codec.input(content({"omitted": True}))
        prefix = []
        if not kept:
            budget = min(self.overlap, self.capacity - RESERVE - len(self.codec.input(opening).ids))
        for pair in reversed(self.pairs[: len(self.pairs) - len(kept)]):
            small = replace(pair, opening=None, prompt=omitted, supervise=False)
            if best + len(small) > budget:
                break
            prefix.append(small)
            best += len(small)
        self.pairs = [*reversed(prefix), *(replace(p, supervise=False) for p in kept)]
        self.state = None
        for pair in kept:
            text = pair.prompt.text.removeprefix(USER).removesuffix(END + "\n" + ASSISTANT)
            self.state = decode(json.loads(text), self.state)
        self.length = best
        self.number += 1

    def prepare(self, trace, *, force_rollover=False):
        """Prepare exactly once per state. Return the just-closed window, if any."""
        if self.pending is not None:
            raise ValueError("Decision already pending")
        opening = content(project(trace, opening=True))
        message = content(project(trace, opening=False)) if self.pairs else opening
        prompt = self.codec.input(message)
        available = self.capacity - RESERVE - len(prompt.ids)
        closed = None
        if self.pairs and (force_rollover or self.length > available):
            closed = self.pack()
            self._retain(available, opening)
            if self.state is None:
                message = opening
                prompt = self.codec.input(message)
        state = decode(json.loads(message), self.state)
        view = trace.visible()
        for field, default in (
            ("page", None),
            ("destinations", []),
            ("recalled", []),
            ("mood", None),
        ):
            if state[field] != view.get(field, default):
                raise ValueError(f"Reconstructed {field} differs from simulator")
        self.state = state
        self.pending = (opening, prompt)
        return closed

    def _check_space(self):
        opening, prompt = self.pending
        if self.length + len(prompt.ids) + RESERVE > self.capacity:
            sizes = {k: len(self.codec.body(content(v))) for k, v in json.loads(opening).items()}
            raise ValueError(f"Oversized state (field tokens): {sizes}")

    def request(self):
        self._check_space()
        return "".join(p.prompt.text + p.answer.text for p in self.pairs) + self.pending[1].text

    def commit(self, decision, key, *, supervise=True):
        self._check_space()
        pair = Pair(*self.pending, self.codec.answer(decision), key, supervise)
        self.length += len(pair)
        self.pairs.append(pair)
        self.pending = None
