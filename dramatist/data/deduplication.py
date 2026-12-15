"""Online duplicate detection over retained conversation prefixes."""

import numpy as np


class Deduplicator:
    def __init__(self, capacity, threshold):
        self.threshold = threshold
        self.count = 0
        self.seen = set()
        self.vectors = None
        self.capacity = capacity

    def duplicate(self, text, vector):
        if vector is None:
            # A keywords-only diagnostic has no embeddings.
            if text in self.seen:
                return True
            self.seen.add(text)
            return False
        if self.vectors is None:
            self.vectors = np.empty((self.capacity, len(vector)))
        n = self.count
        if n and np.max(self.vectors[:n] @ vector) >= self.threshold:
            return True
        self.vectors[n] = vector
        self.count += 1
        return False
