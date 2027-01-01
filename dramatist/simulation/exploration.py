"""One private decision, zero or one navigation, then one subconscious update."""

import json
from typing import Literal

from pydantic import Field, model_validator

from .browsing import (
    Action,
    Back,
    Failure,
    LegacyAction,
    Page,
    Search,
    Visit,
    destination,
    legacy_destination,
)
from .episodic import Change, Experience, Graph, Mood, Record, Settings, Subconscious, Unit


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


class Decision(Record):
    thought: str = Field(pattern=r"\S")
    origin: Literal["inference", "invention"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    action: Action | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="before")
    @classmethod
    def ordered(cls, value):
        if isinstance(value, dict):
            expected = [k for k in ("thought", "origin", "action") if value.get(k) is not None]
            if list(value) != expected:
                raise ValueError("Expected thought, optional origin, then optional action")
        return value

    @classmethod
    def parse(cls, line):
        return cls.model_validate(json.loads(line, object_pairs_hook=unique_fields))


class LegacyDecision(Decision):
    """Read archived navigation without accepting it from the teacher or stdin."""

    action: LegacyAction


class Event(Record):
    decision: Decision | LegacyDecision
    result: Page | Failure | None = None
    changes: tuple[Change, ...]
    activation: tuple[Unit, ...]
    recalled: tuple[int, ...]
    mood: Mood


class Trace(Record):
    version: Literal[1, 2] = 2
    # Branches retain the exact decisions and pre-decision views of a v1 prefix.
    legacy_steps: int = Field(default=0, ge=0, exclude_if=lambda n: n == 0)
    seed: int
    settings: Settings
    graph: Graph
    events: tuple[Event, ...] = ()
    # Successful observations in navigation order. Never expose this list to the model.
    history: tuple[int, ...] = ()

    @classmethod
    def start(cls, settings, seed):
        return cls(seed=seed, settings=settings, graph=Graph(mood=settings.rest))

    @property
    def current(self):
        return self.events[self.history[-1]].result if self.history else None

    def branch(self):
        if self.version == 1:
            return self.model_copy(update={"version": 2, "legacy_steps": len(self.events)})
        return self

    def remembered_urls(self):
        """Only recent results and sources of memories actually in recall grant access."""
        for event in reversed(self.events[-self.settings.recent_count :]):
            if event.result:
                yield event.result.url
        for i in self.graph.recalled:
            yield from self.graph.nodes[i].sources

    def destinations(self):
        # Keep search result numbers aligned with their links. Never enumerate the archive.
        entries = {}
        if self.current:
            for link in self.current.links:
                entries.setdefault(link.url, link.model_dump())
        for url in self.remembered_urls():
            if not self.current or url != self.current.url:
                entries.setdefault(url, {"url": url})
        return [dict(id=i, **item) for i, item in enumerate(entries.values(), 1)]

    def visible(self):
        recent = []
        for event in self.events[-self.settings.recent_count :]:
            item = event.decision.model_dump(mode="json", exclude_none=True)
            if (
                self.version == 2
                and event.decision.action
                and not isinstance(event.decision.action, Search)
            ):
                # A past ID belongs to a different menu. Its result URL identifies the visit.
                item["action"] = {"op": "visit"}
            if event.result:
                item["url"] = event.result.url
                if isinstance(event.result, Failure):
                    item["error"] = event.result.error
            recent.append(item)
        state = {
            "recent": recent,
            "recalled": [self.graph.nodes[i].visible() for i in self.graph.recalled],
            "mood": self.graph.mood.model_dump(),
        }
        if self.version == 1:
            if self.current:
                state["page"] = self.current.model_dump(mode="json")
                state["can_back"] = len(self.history) > 1
        else:
            if self.current:
                state["page"] = self.current.model_dump(mode="json", exclude={"links"})
            if destinations := self.destinations():
                state["destinations"] = destinations
        return state

    def resolve(self, action):
        if self.version == 1:
            available = set(self.remembered_urls())
            if self.current:
                available.add(self.current.url)
            previous = self.events[self.history[-2]].result if len(self.history) > 1 else None
            return legacy_destination(
                action, self.settings.search_url, self.current, available, previous
            )
        return destination(action, self.settings.search_url, self.destinations())

    def navigate(self, action, visit):
        url = self.resolve(action)
        if visit is None:
            raise ValueError("Web access is disabled")
        if isinstance(action, Back):  # v1 replay only
            return self.events[self.history[-2]].result, self.history[:-1]
        if isinstance(action, Visit) and url in self.remembered_urls():
            # Resolve permission first. A hidden URL can never become a menu item via cache.
            for event in reversed(self.events):
                if isinstance(event.result, Page) and event.result.url == url:
                    return event.result, (*self.history, len(self.events))
        result = visit(url)
        if isinstance(result, Failure):
            return result, self.history
        return result, (*self.history, len(self.events))


class Exploration:
    def __init__(self, trace, *, subconscious=None, visit=None):
        self.trace = trace.branch()
        self.subconscious = subconscious or Subconscious(trace.settings)
        self.visit = visit

    def step(self, decision: Decision):
        trace = self.trace
        experiences = [Experience(text=decision.thought, origin=decision.origin or "thought")]
        result, history = None, trace.history
        if decision.action:
            result, history = trace.navigate(decision.action, self.visit)
            text = result.text if isinstance(result, Page) else result.error
            experiences.append(Experience(text=text, origin="observation", url=result.url))
        graph, changes = self.subconscious.advance(
            trace.graph, experiences, seed=trace.seed, step=len(trace.events) + 1
        )
        event = Event(
            decision=decision,
            result=result,
            changes=changes,
            activation=graph.activation,
            recalled=graph.recalled,
            mood=graph.mood,
        )
        self.trace = trace.model_copy(
            update={
                "events": (*trace.events, event),
                "graph": graph,
                "history": history,
            }
        )
        return event
