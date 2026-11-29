"""Summarize grasp attempts and strict task events measured during a rollout."""

import numpy as np


def first_task_failure(physical, stop_event):
    """Find the earliest failed strict prerequisite or the recorded evaluation stop.

    The physical gate requires three distinct control frames. If two failures share a
    frame, report the violated prerequisite and keep the stop event separately.
    """
    if stop_event is None:
        return None
    grasp = physical["knob_grasp_frame"]
    unlock = physical["unlock_frame"]
    gap = physical["gap_frame"]
    failures = []
    if unlock is not None and (grasp is None or grasp >= unlock):
        failures.append(dict(frame=unlock, phase="grasp", reason="unlock_without_prior_grasp"))
    if gap is not None and (unlock is None or unlock >= gap):
        failures.append(dict(frame=gap, phase="unlock", reason="gap_without_prior_unlock"))
    return min([*failures, stop_event], key=lambda event: event["frame"])


def grasp_attempts(gripper_target, pre_error, first_contact):
    closed = np.asarray(gripper_target) <= 0.014
    transitions = np.diff(np.r_[False, closed, False].astype(int))
    starts = np.flatnonzero(transitions == 1)
    stops = np.flatnonzero(transitions == -1)
    pre_error = np.asarray(pre_error)
    attempts = []
    for start, stop in zip(starts, stops, strict=True):
        if first_contact is not None and start > first_contact:
            break
        attempts.append(
            dict(
                first_frame=int(start),
                stop_frame_exclusive=int(stop),
                off_target_at_close=bool(pre_error[start] > 0.012),
                achieved_bilateral_grasp=bool(first_contact is not None and start <= first_contact < stop),
            )
        )
    recovered = bool(
        attempts and attempts[-1]["achieved_bilateral_grasp"]
        and any(a["off_target_at_close"] for a in attempts[:-1])
    )
    return dict(
        attempts=attempts,
        first_close_succeeded=bool(attempts and attempts[0]["achieved_bilateral_grasp"]),
        missed_off_target=any(
            a["off_target_at_close"] and not a["achieved_bilateral_grasp"] for a in attempts
        ),
        recovered_after_off_target_close=recovered,
    )
