"""Validate persisted simulated door outcomes at the ingestion boundary."""

from math import isfinite

STRICT_THRESHOLDS = {
    "final_door_angle_deg_exclusive": 29.0,
    "finger_force_n": 3.0,
    "unlock_handle_angle_deg": 43.5,
    "unlock_latch_m": 0.0154,
    "knob_gap_angle_deg": 10.0,
    "min_camera_clearance_m": 0.01,
    "max_arm_contact_n": 2.0,
}


def validate_physics(row, policy_hz):
    physical = row["physical"]
    frames = row["frames"]
    peak, excess, dwell = row["peak_arm_rad_s"], row["seconds_above_limit"], row["hold_s"]
    if (
        type(row["strict"]) is not bool
        or type(frames) is not int
        or frames <= 0
        or not all(
            type(v) in (float, int) and isfinite(v) and v >= 0 for v in (peak, excess, dwell)
        )
        or physical["frames"] != frames
        or physical["thresholds"] != STRICT_THRESHOLDS
        or physical["finite_evidence"] is not True
        or physical["sample_alignment"] != "post_action_physics"
        or (peak > 1.0) != (excess > 0.0)
    ):
        raise ValueError("incomplete or inconsistent closed-loop physics evidence")
    if not row["strict"]:
        failure = row["first_failure"]
        if (
            not isinstance(failure, dict)
            or not 0 <= failure["frame"] < frames
            or not failure["phase"]
        ):
            raise ValueError("rejected rollout lacks a first physical failure or timeout")
        return
    events = [physical[k] for k in ("knob_grasp_frame", "unlock_frame", "gap_frame")]
    ordered = (
        all(type(v) is int for v in events) and 0 <= events[0] < events[1] < events[2] < frames
    )
    forces = physical["final_finger_force_n"] + physical["knob_hold_min_finger_force_n"]
    angle, clearance, contact, opposed = (
        physical[k]
        for k in (
            "final_door_angle_deg",
            "min_camera_clearance_m",
            "max_arm_contact_n",
            "final_knob_force_dot_n2",
        )
    )
    if (
        not ordered
        or physical["accepted"] is not True
        or row["first_failure"] is not None
        or physical["reasons"]
        or physical["behavior_family"] != "knob_hold_open"
        or physical["final_contact_object"] != "knob"
        or physical["knob_hold_first_loss_frame"] is not None
        or physical["knob_hold_start_frame"] != events[2]
        or physical["knob_hold_checked_frames"] != frames - events[2]
        or physical["knob_hold_contact_fraction"] != 1.0
        or physical["grasp_unlock_gap_ordered"] is not True
        or len(forces) != 4
        or not all(isfinite(v) for v in [*forces, angle, clearance, contact, opposed])
        or min(forces) < STRICT_THRESHOLDS["finger_force_n"]
        or opposed >= 0
        or angle <= STRICT_THRESHOLDS["final_door_angle_deg_exclusive"]
        or clearance < STRICT_THRESHOLDS["min_camera_clearance_m"]
        or not 0 <= contact <= STRICT_THRESHOLDS["max_arm_contact_n"]
        or peak > 1.0
        or excess != 0
        or not 1 <= dwell <= frames / policy_hz
    ):
        raise ValueError("strict label disagrees with measured events, grip, safety or dwell")
