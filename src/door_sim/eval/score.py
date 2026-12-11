"""Rows are post-physics samples at 120 Hz, with hinge/handle in degrees and latch in metres."""
import numpy as np

from door_sim.env.contract import finite

FIELDS = ["hinge_deg", "handle_deg", "latch_m", "left_knob_n", "right_knob_n", "tcp_distance_m",
          "arm_collision_n", *[f"joint{i}_velocity_rad_s" for i in range(1, 7)]]
HOLD_TICKS = 60
SPEED_LIMIT = 5.0
GRASP_DISTANCE = 0.015
GRASP_FORCE = 3.0
UNLOCK_DEG = 43.5
UNLOCK_LATCH_M = 0.0154
OPEN_DEG = 30.0
MAX_CONTACT_FORCE_N = 600.0


class OpenTracker:
    """Incrementally tracks milestones, open-hold streak, peak force, and velocity."""

    def __init__(self):
        self.hold = 0
        self.peak_hold = 0
        self.reached = False
        self.grasped = False
        self.unlocked = False
        self.max_single_finger = 0.0
        self.peak_vel = 0.0

    def update(self, trace):
        self.reached |= bool(np.any(trace[:, 5] <= GRASP_DISTANCE))
        self.grasped |= bool(np.any(trace[:, 3:5].min(axis=1) >= GRASP_FORCE))
        self.unlocked |= bool(np.any((trace[:, 1] >= UNLOCK_DEG) & (trace[:, 2] >= UNLOCK_LATCH_M)))
        self.max_single_finger = max(self.max_single_finger, float(trace[:, 3:5].max()))
        self.peak_vel = max(self.peak_vel, float(np.abs(trace[:, 7:]).max()))
        for angle in trace[:, 0]:
            self.hold = self.hold + 1 if angle >= OPEN_DEG else 0
            if self.hold > self.peak_hold:
                self.peak_hold = self.hold

    @property
    def overspeed(self):
        return self.peak_vel > SPEED_LIMIT

    @property
    def opened(self):
        return (self.reached and self.grasped and self.unlocked
                and self.peak_hold >= HOLD_TICKS and not self.overspeed
                and self.max_single_finger <= MAX_CONTACT_FORCE_N)


def score(samples):
    a = finite(np.asarray(samples).reshape(-1, len(FIELDS)), "scorecard")
    open_frames = a[:, 0] >= OPEN_DEG
    boundaries = np.flatnonzero(np.diff(np.r_[False, open_frames, False]))
    longest = max(np.diff(boundaries.reshape(-1, 2), axis=1).ravel(), default=0)
    peak = float(np.abs(a[:, 7:]).max())
    max_single_finger = float(a[:, 3:5].max())
    reached = bool(np.any(a[:, 5] <= GRASP_DISTANCE))
    grasped = bool(np.any(a[:, 3:5].min(axis=1) >= GRASP_FORCE))
    unlocked = bool(np.any((a[:, 1] >= UNLOCK_DEG) & (a[:, 2] >= UNLOCK_LATCH_M)))
    held = reached and grasped and unlocked and longest >= HOLD_TICKS
    opened = bool(held and peak <= SPEED_LIMIT and max_single_finger <= MAX_CONTACT_FORCE_N)
    flags = dict(reached_knob=reached, grasped_knob=grasped, unlocked_latch=unlocked, opened_door=opened)
    missed = next((name for name, ok in flags.items() if not ok), "none")
    if peak > SPEED_LIMIT:
        failure = "joint_velocity"
    elif held and max_single_finger > MAX_CONTACT_FORCE_N:
        failure = "contact_force"
    else:
        failure = missed
    return dict(**flags, peak_joint_vel_rad_s=peak, max_arm_collision_n=float(a[:, 6].max()),
                failure_stage=failure,
                min_tcp_distance_m=float(a[:, 5].min()), max_bilateral_force_n=float(a[:, 3:5].min(axis=1).max()),
                max_single_finger_n=max_single_finger, final_handle_deg=float(a[-1, 1]),
                max_handle_deg=float(a[:, 1].max()), max_latch_m=float(a[:, 2].max()), max_hinge_deg=float(a[:, 0].max()),
                final_hinge_deg=float(a[-1, 0]), longest_open_s=float(longest / 120))
