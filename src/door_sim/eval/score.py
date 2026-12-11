"""Rows are post-physics samples at 120 Hz, with hinge/handle in degrees and latch in metres."""
import numpy as np

from door_sim.env.contract import finite

FIELDS = ["hinge_deg", "handle_deg", "latch_m", "left_knob_n", "right_knob_n", "tcp_distance_m",
          "arm_collision_n", *[f"joint{i}_velocity_rad_s" for i in range(1, 7)]]
MAX_CONTACT_FORCE_N = 600.0


def score(samples):
    a = finite(np.asarray(samples).reshape(-1, len(FIELDS)), "scorecard")
    open_frames = a[:, 0] >= 30.
    boundaries = np.flatnonzero(np.diff(np.r_[False, open_frames, False]))
    longest = max(np.diff(boundaries.reshape(-1, 2), axis=1).ravel(), default=0)
    peak = float(np.abs(a[:, 7:]).max())
    max_single_finger = float(a[:, 3:5].max())
    reached = bool(np.any(a[:, 5] <= .015))
    grasped = bool(np.any(a[:, 3:5].min(axis=1) >= 3.))
    unlocked = bool(np.any((a[:, 1] >= 43.5) & (a[:, 2] >= .0154)))
    opened = bool(reached and grasped and unlocked and longest >= 60 and peak <= 5.
                  and max_single_finger <= MAX_CONTACT_FORCE_N)
    flags = dict(reached_knob=reached, grasped_knob=grasped, unlocked_latch=unlocked, opened_door=opened)
    missed = next((name for name, ok in flags.items() if not ok), "none")
    if peak > 5.:
        failure = "joint_velocity"
    elif reached and grasped and unlocked and longest >= 60 and max_single_finger > MAX_CONTACT_FORCE_N:
        failure = "contact_force"
    else:
        failure = "none" if opened else missed
    return dict(**flags, peak_joint_vel_rad_s=peak, max_arm_collision_n=float(a[:, 6].max()),
                failure_stage=failure,
                min_tcp_distance_m=float(a[:, 5].min()), max_bilateral_force_n=float(a[:, 3:5].min(axis=1).max()),
                max_single_finger_n=max_single_finger, final_handle_deg=float(a[-1, 1]),
                max_handle_deg=float(a[:, 1].max()), max_latch_m=float(a[:, 2].max()), max_hinge_deg=float(a[:, 0].max()),
                final_hinge_deg=float(a[-1, 0]), longest_open_s=float(longest / 120))
