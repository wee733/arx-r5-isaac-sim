"""Verify the measured failure that prompted a learned-to-expert handover."""

import hashlib
import numpy as np
from scipy.spatial.transform import Rotation


def measured_failure(trace, fps):
    error, opening, contact = trace[-1]
    if not np.isfinite(trace).all() or error < 0.012 or contact >= 3:
        raise ValueError("missing measured off-target grip failure")
    if opening <= 0.014:
        return "closed_off_target"
    window = round(0.5 * fps)
    if len(trace) < window or trace[-window, 0] - error > 0.0015:
        raise ValueError("takeover preceded measured approach stall")
    return "stalled_off_target"


def verify(episode, frames, labels, original, replay, replay_trace, fps):
    recorded = episode["policy"]
    np.testing.assert_array_equal(frames, recorded["frame"][:])
    if (
        not len(frames)
        or np.any(np.diff(frames) != 1)
        or labels[frames].any()
        or episode.attrs["disturbance_m"] != 0
    ):
        raise ValueError(
            "learned approach must be an unlabelled, contiguous, unperturbed policy segment"
        )
    raw = recorded["raw_action"][:]
    executed = episode["executed_action"][:][frames]
    if raw.shape != (len(frames), 7) or not np.isfinite(raw).all():
        raise ValueError("invalid raw policy outputs")
    np.testing.assert_allclose(raw[:, :3], executed[:, :3], atol=1e-6, rtol=0)
    np.testing.assert_allclose(np.clip(raw[:, 6], 0, 0.044), executed[:, 7], atol=1e-6, rtol=0)
    error = Rotation.from_rotvec(raw[:, 3:6]).inv() * Rotation.from_quat(executed[:, 3:7])
    if error.magnitude().max() > 1e-6:
        raise ValueError("learned rotation differs from executed wire action")
    source_trace = recorded["post_error_grip_min_knob_force"][:]
    state = episode["obs_pre/state"][:]
    following = frames + 1
    goal = episode["obs_pre/grasp_target_mount"][:][following, :3, 3]
    gap = np.linalg.norm(goal - state[following, :3], axis=1)
    force = episode["post_physics/knob_contact_n"][:][frames, -1].min(axis=1)
    np.testing.assert_allclose(
        source_trace, np.c_[gap, state[following, 6], force], atol=1e-6, rtol=0
    )
    for report, trace in (
        (original, source_trace),
        (replay, replay_trace["policy_post_error_grip_min_knob_force"]),
    ):
        if trace.shape != (len(frames), 3):
            raise ValueError("missing policy-stage physics in original or independent replay")
        event = report["events"]["policy_failure"]
        if event["reason"] != measured_failure(trace, fps) or event["policy_frames"] != len(
            frames
        ):
            raise ValueError("reported takeover disagrees with measured policy failure")
        np.testing.assert_allclose(
            trace[-1],
            [event["residual_m"], event["measured_finger_m"], event["min_knob_force_n"]],
            rtol=0,
            atol=1e-6,
        )
    switch = original["events"]["takeover"]
    if (
        switch["frame"] != frames[-1] + 1
        or switch["checkpoint"] != episode.attrs["policy_checkpoint"]
    ):
        raise ValueError("checkpoint or physical takeover frame mismatch")
    requested = frames[:: round(fps * 4 / 15)]
    stamps = episode["obs_pre/timestamp_s"][:][requested]
    rpc = switch["rpc_requests"]
    np.testing.assert_allclose([r["timestamp_s"] for r in rpc], stamps, rtol=0, atol=1e-6)
    for r, x in zip(rpc, state[requested], strict=True):
        if r["state_sha256"] != hashlib.sha256(x).hexdigest():
            raise ValueError("RPC state differs from the recorded pre-action state")
    return switch["reason"]
