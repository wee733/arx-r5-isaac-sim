import numpy as np
import pytest

from door_stack.teacher.feedback_expert import EpisodeRejected
from door_stack.teacher.sim_dagger import center_open_fingers


class MeasuredApproach:
    hz = 30

    def __init__(self, residuals, unsafe_frame=None):
        self.record = self
        self.frames = 0
        self.first_failure = None
        self.residuals = residuals
        self.unsafe_frame = unsafe_frame

    def tool(self):
        pose = np.eye(4)
        pose[0, 3] = -self.residuals[self.frames]
        return pose

    def grasp(self):
        return np.eye(4)

    def step(self, action, label, phase):
        np.testing.assert_array_equal(action, label)
        assert action[-1] == pytest.approx(.044) and phase == "recover_alignment"
        self.frames += 1
        if self.frames == self.unsafe_frame:
            self.first_failure = "arm_speed"


def test_long_converging_approach_keeps_the_existing_settling_requirement():
    residuals = np.r_[np.linspace(.048, .0041, 300), [.003] * 7, .0042, [.0035] * 8]
    expert = MeasuredApproach(residuals)
    assert center_open_fingers(expert) == pytest.approx(.0035)
    assert expert.frames == len(residuals) - 1


def test_repeated_oscillation_does_not_renew_stall_window():
    expert = MeasuredApproach(np.r_[.032, np.tile([.030, .040], 106)])
    with pytest.raises(EpisodeRejected, match="stalled"):
        center_open_fingers(expert)
    assert expert.frames == 1 + 7 * expert.hz


def test_safety_latches_even_during_continuing_progress():
    expert = MeasuredApproach(np.linspace(.048, .0041, 301), unsafe_frame=216)
    with pytest.raises(EpisodeRejected, match="physical safety"):
        center_open_fingers(expert)
    assert expert.frames == 216
