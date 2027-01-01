"""Reconstruct One's archived states and decisions without network access."""

from itertools import pairwise

from dramatist.simulation.exploration import snapshots

__all__ = ["decisions", "snapshots"]


def decisions(trace):
    """Rebuild each pre-action view, including source lists as of that step."""
    for past, current in pairwise(snapshots(trace)):
        yield past.visible(), current.events[-1].decision
