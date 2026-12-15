"""Transition probabilities and activation-weighted graph walks."""

import numpy as np


def transitions(index, links):
    count = len(index)
    edges = np.zeros((count, count))
    for left, right in links:
        i, j = index[left], index[right]
        if i == j or edges[i, j]:
            raise ValueError(f"Invalid edge {left}, {right}")
        edges[i, j] = edges[j, i] = 1
    if not edges.any(axis=1).all():
        raise ValueError("Walks require neighbours for every node")
    neighbours = [np.flatnonzero(row) for row in edges]
    return neighbours, edges / edges.sum(axis=1, keepdims=True)


def walk(rng, activation, hot, adjacency, config):
    def draw(candidates):
        weights = activation[candidates]
        peak = weights.max()
        if not peak:
            return rng.choice(candidates)
        weights = (weights / peak) ** (1 / config.walk_temperature)
        return rng.choices(candidates, weights=weights)[0]

    path = [draw(hot if len(hot) else np.arange(len(activation)))]
    for _ in range(config.steps):
        neighbours = adjacency[path[-1]]
        active = neighbours[activation[neighbours] >= config.hot_threshold]
        path.append(draw(active if len(active) else neighbours))
    return path
