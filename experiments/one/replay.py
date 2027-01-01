"""Reconstruct One's archived states and decisions without network access."""

from itertools import pairwise

from dramatist.simulation.browsing import Page
from dramatist.simulation.exploration import Trace


def snapshots(trace):
    """Replay the initial state and each checkpoint without using future sources."""
    past = Trace.start(trace.settings, trace.seed)
    if trace.legacy_steps and (trace.version != 2 or trace.legacy_steps > len(trace.events)):
        raise ValueError("Invalid legacy prefix")
    if trace.version == 1 or trace.legacy_steps:
        past = past.model_copy(update={"version": 1})
    yield past
    for event in trace.events:
        action = event.decision.action
        if bool(action) != bool(event.result) or len(event.changes) != 1 + bool(action):
            raise ValueError("Inconsistent event")
        history = past.history
        if action:
            # Replay the same ID resolution and cache policy, substituting the recorded
            # response for a live fetch. Cached observations must match exactly.
            result, history = past.navigate(action, lambda url, saved=event.result: saved)
            if result != event.result:
                raise ValueError("Visit did not restore the saved page")
        nodes = list(past.graph.nodes)
        for pos, change in enumerate(event.changes):
            if not 0 <= change.index < len(trace.graph.nodes):
                raise ValueError("Invalid memory index")
            if any(not 0 <= i < len(nodes) for i in change.conflicts):
                raise ValueError("Unknown conflict reference")
            if change.created:
                if change.index != len(nodes):
                    raise ValueError("Inconsistent node order")
                # The final node may have acquired additional URLs much later.
                node = trace.graph.nodes[change.index]
                if any(not 0 <= i < len(nodes) for i in node.links):
                    raise ValueError("Unknown memory link")
                text = event.decision.thought
                if pos:
                    text = (
                        event.result.text if isinstance(event.result, Page) else event.result.error
                    )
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
            or len(event.recalled) > trace.settings.recall_count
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
        if len(past.events) == trace.legacy_steps:
            past = past.branch()
        yield past
    if past != trace:
        raise ValueError("Archive does not match its event history")


def decisions(trace):
    """Rebuild each pre-action view, including source lists as of that step."""
    for past, current in pairwise(snapshots(trace)):
        yield past.visible(), current.events[-1].decision
