"""One private decision, zero or one navigation, then one subconscious update."""

import json
from typing import Literal
from urllib.parse import urldefrag

from pydantic import Field, model_validator

from .browsing import (
    Action,
    Back,
    Failure,
    Find,
    LegacyAction,
    Page,
    Scroll,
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
    version: Literal[1, 2, 3] = 3
    # Branches retain the exact decisions and pre-decision views of a v1 prefix.
    legacy_steps: int = Field(default=0, ge=0, exclude_if=lambda n: n == 0)
    # Total v1 and v2 prefix length before failure annotations became visible.
    untracked_steps: int = Field(default=0, ge=0, exclude_if=lambda n: n == 0)
    # Exact requested URL -> (failures since last success, latest error).
    failures: dict[str, tuple[int, str]] = Field(default_factory=dict, exclude_if=lambda d: not d)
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
        if self.version == 3:
            return self
        # Reconstruct the original request, even if a redirect changed the result URL.
        failures = {}
        for _ in snapshots(self, collect_failures=failures):
            pass
        return self.model_copy(
            update={
                "version": 3,
                "legacy_steps": len(self.events) if self.version == 1 else self.legacy_steps,
                "untracked_steps": len(self.events),
                "failures": failures,
            }
        )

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
        if self.version == 3:
            for url, (count, error) in self.failures.items():
                if url in entries:
                    entries[url].update(failure_count=count, last_error=error)
        return [dict(id=i, **item) for i, item in enumerate(entries.values(), 1)]

    def visible(self):
        recent = []
        for event in self.events[-self.settings.recent_count :]:
            item = event.decision.model_dump(mode="json", exclude_none=True)
            if (
                self.version >= 2
                and event.decision.action
                and not isinstance(event.decision.action, (Search, Scroll, Find))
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
                state["page"] = self.current.visible(links=True)
                state["can_back"] = len(self.history) > 1
        else:
            if self.current:
                state["page"] = self.current.visible()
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
        if isinstance(action, (Scroll, Find)):
            page = self.current
            if not page or page.passage is None:
                raise ValueError("No readable document open")
            if isinstance(action, Scroll):
                index = page.passage + (1 if action.direction == "down" else -1)
                if not 1 <= index <= page.passages:
                    raise ValueError("Cannot scroll past the document boundary")
            return page.url
        return destination(action, self.settings.search_url, self.destinations())

    def read_local(self, action, url):
        page = self.current
        if not page or page.passage is None:
            return None
        source = page.source if page.source is not None else self.history[-1]
        if source > self.history[-1]:
            raise ValueError("Future document reference")
        original = self.events[source].result
        if (
            not isinstance(original, Page)
            or original.document is None
            or original.passages != page.passages
            or urldefrag(original.url).url != urldefrag(page.url).url
        ):
            raise ValueError("Invalid document reference")
        document = original.document
        if isinstance(action, Scroll):
            index = page.passage - 1 + (1 if action.direction == "down" else -1)
            return document.view(url, index, source)
        if isinstance(action, Find):
            return document.find(page, action.text, source)
        if (
            isinstance(action, Visit)
            and urldefrag(url).url == urldefrag(page.url).url
            and document.section(url) is not None
            and any(link.url == url for link in page.links)
        ):
            return document.open(url, source)
        return None

    def navigate(self, action, visit, *, failures=None):
        url = self.resolve(action)
        if visit is None:
            raise ValueError("Web access is disabled")
        if isinstance(action, Back):  # v1 replay only
            return self.events[self.history[-2]].result, self.history[:-1]
        local = self.read_local(action, url)
        if local is not None:
            if isinstance(local, Failure):
                return local, self.history
            if failures is not None and isinstance(action, Visit):
                failures.pop(url, None)
            return local, (*self.history, len(self.events))
        if isinstance(action, Visit) and url in self.remembered_urls():
            # Resolve permission first. A hidden URL can never become a menu item via cache.
            for i in reversed(range(len(self.events))):
                result = self.events[i].result
                if isinstance(result, Page) and result.url == url:
                    if result.document is not None:
                        result = result.model_copy(update={"document": None, "source": i})
                    break
            else:
                result = visit(url)
        else:
            result = visit(url)
        if failures is not None:
            if isinstance(result, Failure):
                count, _ = failures.get(url, (0, None))
                failures[url] = (count + 1, result.error)
            else:
                failures.pop(url, None)
                failures.pop(result.url, None)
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
        failures = trace.failures.copy()
        if decision.action:
            result, history = trace.navigate(decision.action, self.visit, failures=failures)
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
                "failures": failures,
            }
        )
        return event


def snapshots(trace, *, collect_failures=None):
    """Replay the initial state and each checkpoint without using future sources."""
    failures = {}
    past = Trace.start(trace.settings, trace.seed)
    if trace.legacy_steps and (trace.version == 1 or trace.legacy_steps > len(trace.events)):
        raise ValueError("Invalid legacy prefix")
    if trace.version == 3:
        if not trace.legacy_steps <= trace.untracked_steps <= len(trace.events):
            raise ValueError("Invalid untracked prefix")
    elif trace.untracked_steps:
        raise ValueError("Invalid untracked prefix")
    if trace.version == 1 or trace.legacy_steps:
        past = past.model_copy(update={"version": 1})
    elif trace.version == 2 or trace.untracked_steps:
        past = past.model_copy(update={"version": 2})
    yield past
    for event in trace.events:
        past = replay_event(past, event, trace.graph.nodes, failures)
        if len(past.events) == trace.legacy_steps:
            past = past.model_copy(update={"version": 2, "legacy_steps": trace.legacy_steps})
        if len(past.events) == trace.untracked_steps:
            past = past.model_copy(update={"version": 3, "untracked_steps": trace.untracked_steps})
        if past.version == 3:
            past = past.model_copy(update={"failures": failures.copy()})
        yield past
    if past != trace:
        raise ValueError("Archive does not match its event history")
    if collect_failures is not None:
        collect_failures.update(failures)


def replay_event(past, event, archive_nodes, failures):
    """Apply saved changes without re-embedding, sampling recall or contacting the web."""
    action = event.decision.action
    if bool(action) != bool(event.result) or len(event.changes) != 1 + bool(action):
        raise ValueError("Inconsistent event")
    history = past.history
    if action:
        # Replay the same ID resolution and cache policy, substituting the recorded
        # response for a live fetch. Cached observations must match exactly.
        result, history = past.navigate(
            action, lambda url, saved=event.result: saved, failures=failures
        )
        if result != event.result:
            raise ValueError("Visit did not restore the saved page")
    nodes = list(past.graph.nodes)
    for pos, change in enumerate(event.changes):
        if not 0 <= change.index < len(archive_nodes):
            raise ValueError("Invalid memory index")
        if any(not 0 <= i < len(nodes) for i in change.conflicts):
            raise ValueError("Unknown conflict reference")
        if change.created:
            if change.index != len(nodes):
                raise ValueError("Inconsistent node order")
            # The final node may have acquired additional URLs much later.
            node = archive_nodes[change.index]
            if any(not 0 <= i < len(nodes) for i in node.links):
                raise ValueError("Unknown memory link")
            text = event.decision.thought
            if pos:
                text = event.result.text if isinstance(event.result, Page) else event.result.error
            if node.formed != len(past.events) + 1 or node.text != text:
                raise ValueError("Inconsistent memory content or formation step")
            nodes.append(node.model_copy(update={"sources": ()}))
        if change.index >= len(nodes):
            raise ValueError("Unknown memory reference")
        node = nodes[change.index]
        expected = "observation" if pos else event.decision.origin or "thought"
        if node.origin != expected:
            raise ValueError("Inconsistent memory origin")
        if pos and event.result.url not in node.sources:
            nodes[change.index] = node.model_copy(
                update={"sources": (*node.sources, event.result.url)}
            )
    if (
        len(event.activation) != len(nodes)
        or len(event.recalled) > past.settings.recall_count
        or len(set(event.recalled)) != len(event.recalled)
        or any(not 0 <= idx < len(nodes) for idx in event.recalled)
    ):
        raise ValueError("Inconsistent recall or activation")
    graph = past.graph.model_copy(
        update={
            "nodes": tuple(nodes),
            "activation": event.activation,
            "recalled": event.recalled,
            "mood": event.mood,
        }
    )
    past = past.model_copy(
        update={"events": (*past.events, event), "graph": graph, "history": history}
    )
    return past
