"""Rows are post-physics samples at 120 Hz, with hinge/handle in degrees and latch in metres."""
import numpy as np

from door_sim.env.contract import finite

FIELDS = ["hinge_deg", "handle_deg", "latch_m", "left_knob_n", "right_knob_n", "tcp_distance_m",
          "arm_collision_n", *[f"joint{i}_velocity_rad_s" for i in range(1, 7)]]


def score(samples):
    a = finite(np.asarray(samples).reshape(-1, len(FIELDS)), "scorecard")
    open_frames = a[:, 0] >= 30.
    boundaries = np.flatnonzero(np.diff(np.r_[False, open_frames, False]))
    longest = max(np.diff(boundaries.reshape(-1, 2), axis=1).ravel(), default=0)
    peak = float(np.abs(a[:, 7:]).max())
    flags = dict(reached_knob=bool(np.any(a[:, 5] <= .015)), grasped_knob=bool(np.any(a[:, 3:5].min(axis=1) >= 3.)),
                 unlocked_latch=bool(np.any((a[:, 1] >= 43.5) & (a[:, 2] >= .0154))),
                 opened_door=bool(longest >= 60 and peak <= 5.))
    missed = next((name for name, reached in flags.items() if not reached), "none")
    return dict(**flags, peak_joint_vel_rad_s=peak, max_arm_collision_n=float(a[:, 6].max()),
                failure_stage="joint_velocity" if peak > 5 else ("none" if flags["opened_door"] else missed),
                min_tcp_distance_m=float(a[:, 5].min()), max_bilateral_force_n=float(a[:, 3:5].min(axis=1).max()),
                max_single_finger_n=float(a[:, 3:5].max()), final_handle_deg=float(a[-1, 1]),
                max_handle_deg=float(a[:, 1].max()), max_latch_m=float(a[:, 2].max()), max_hinge_deg=float(a[:, 0].max()),
                final_hinge_deg=float(a[-1, 0]), longest_open_s=float(longest / 120))
