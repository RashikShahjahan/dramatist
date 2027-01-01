"""One private decision, zero or one navigation, then one subconscious update."""

import json
from typing import Literal

from pydantic import Field, model_validator

from .browsing import Action, Back, Failure, Page, destination
from .episodic import Change, Experience, Graph, Mood, Record, Settings, Subconscious, Unit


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
        def unique(pairs):
            result = dict(pairs)
            if len(result) != len(pairs):
                raise ValueError("Duplicate decision field")
            return result

        return cls.model_validate(json.loads(line, object_pairs_hook=unique))


class Event(Record):
    decision: Decision
    result: Page | Failure | None = None
    changes: tuple[Change, ...]
    activation: tuple[Unit, ...]
    recalled: tuple[int, ...]
    mood: Mood


class Trace(Record):
    version: Literal[1] = 1
    seed: int
    settings: Settings
    graph: Graph
    events: tuple[Event, ...] = ()
    # Index successful visits in the archive. Back restores the exact previous perception.
    history: tuple[int, ...] = ()

    @classmethod
    def start(cls, settings, seed):
        return cls(seed=seed, settings=settings, graph=Graph(mood=settings.rest))

    @property
    def current(self):
        return self.events[self.history[-1]].result if self.history else None

    def visible(self):
        recent = []
        for event in self.events[-self.settings.recent_count :]:
            item = event.decision.model_dump(mode="json", exclude_none=True)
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
        if self.current:
            state["page"] = self.current.model_dump(mode="json")
            state["can_back"] = len(self.history) > 1
        return state

    def resolve(self, action):
        state = self.visible()
        available = {item["url"] for item in state["recent"] if "url" in item}
        available.update(url for memory in state["recalled"] for url in memory["sources"])
        if self.current:
            available.add(self.current.url)
        previous = self.events[self.history[-2]].result if len(self.history) > 1 else None
        return destination(action, self.settings.search_url, self.current, available, previous)

    def navigate(self, action, visit):
        url = self.resolve(action)
        if isinstance(action, Back):
            return self.events[self.history[-2]].result, self.history[:-1]
        if visit is None:
            raise ValueError("Web access is disabled")
        result = visit(url)
        if isinstance(result, Failure):
            return result, self.history
        return result, (*self.history, len(self.events))


class Exploration:
    def __init__(self, trace, *, subconscious=None, visit=None):
        self.trace = trace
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
