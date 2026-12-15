"""Update valence and arousal using the active graph anchors."""

import numpy as np


def update_mood(mood, moods, rendered, hot, relevance, config):
    source = {"walk": rendered, "hot": hot, "matches": np.flatnonzero(relevance)}[
        config.mood_source
    ]
    anchors = moods[source]
    anchors = anchors[anchors.any(axis=1)]
    if len(anchors):
        mood = config.mood_inertia * mood + (1 - config.mood_inertia) * anchors.mean(axis=0)
    else:
        mood *= config.neutral_retention
    return mood
