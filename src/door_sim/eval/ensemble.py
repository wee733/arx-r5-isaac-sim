from collections import deque

import numpy as np

from door_sim.env.contract import OPEN


class TemporalEnsemble:
    """ACT exponential weighting in order of prediction creation, oldest first."""
    def __init__(self, coefficient=.01):
        self.coefficient = coefficient
        self.overlap = deque()

    def action(self, chunk):
        self.overlap.append(chunk)
        predictions = np.stack([window[0] for window in self.overlap])
        weights = np.exp(-self.coefficient*np.arange(len(predictions)))
        target = np.average(predictions, weights=weights, axis=0).astype("f4")
        target[6] = OPEN if target[6] > .5 else 0.
        self.overlap = deque(window[1:] for window in self.overlap if len(window) > 1)
        return target
