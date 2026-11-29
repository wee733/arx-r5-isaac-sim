"""Shape the DLS joint target at every actuator tick, including chunk boundaries."""

import math
import numpy as np

from door_stack.contracts.control import Control


class PositionCommand:
    def __init__(self, control: Control, initial_position):
        self.control = control
        self.last = np.array(initial_position, dtype=float, copy=True)
        self.alpha = -math.expm1(-1 / (control.physics_hz * control.smoothing_time))

    def step(self, raw):
        if not np.isfinite(raw).all():
            raise ValueError("nonfinite IK target")
        if self.control.shape_position:
            bound = self.control.target_rate / self.control.physics_hz
            delta = np.clip(self.alpha * (raw - self.last), -bound, bound)
            self.last = self.last + delta
        else:
            self.last = np.array(raw, copy=True)
        return self.last
