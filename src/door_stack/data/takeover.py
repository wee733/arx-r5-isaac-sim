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


def verify_online(ep, wire, names, phases, labels, recovery, original, replay, replay_trace, fps, station_config):
    from door_stack.contracts.pose_codec import decode
    from door_stack.contracts.takeover import HOLD_MARGIN_S, LOADED_REASONS, OPEN_M, trigger, unlock_margin, recorded_door_offset, recorded_open_stall

    delta = recorded_door_offset(ep["online"])
    open_stall_s = recorded_open_stall(ep["online"])
    actual = replay["events"]["door_reset"]
    np.testing.assert_array_equal(actual["door_offset_station_xyz_m"], delta)
    expected = actual["nominal_door_root_world_m"] + Rotation.from_quat(actual["nominal_station_quaternion_xyzw"]).apply(delta)
    np.testing.assert_allclose(actual["door_root_world_m"], expected, rtol=0, atol=2e-6)
    # Independently reconstruct the original world-space door from the measured
    # first body pose; this also qualifies nominal unperturbed recordings.
    x, y, yaw = ep.attrs["station_offset"]
    origin_rotation = Rotation.from_euler("z", station_config["origin_yaw_deg"], degrees=True)
    mount_xyz = station_config["origin_world_m"] + origin_rotation.apply([x, y, 0.])
    rot = origin_rotation * Rotation.from_euler("z", yaw, degrees=True)
    observed = mount_xyz + rot.apply(ep["obs_pre/object_pose_mount"][0, :3, 3])
    np.testing.assert_allclose(observed, expected, rtol=0, atol=2e-6)
    if np.any(delta) or "door_reset" in original["events"]:
        reset = original["events"]["door_reset"]
        np.testing.assert_array_equal(reset["door_offset_station_xyz_m"], delta)
        np.testing.assert_allclose(reset["door_root_world_m"], observed, rtol=0, atol=2e-6)
    policy = ep["policy"]
    n = len(policy["frame"])
    if not 0 < n < len(phases) or ep.attrs["disturbance_m"] != 0:
        raise ValueError("expected a spontaneous policy failure followed by a live expert intervention")
    np.testing.assert_array_equal(policy["frame"][:], np.arange(n))
    phase = np.asarray(names)[phases]
    np.testing.assert_array_equal(phase == "policy_control", np.arange(len(phase)) < n)
    np.testing.assert_array_equal(labels, np.arange(len(phase)) >= n)
    np.testing.assert_array_equal(recovery, np.isin(phase, ["reopen", "recover_alignment", "loaded_unlock"]))
    if not np.all(np.isin(wire[:, 6], [0., OPEN_M])):
        raise ValueError("live policy or teacher issued a non-binary gripper command")
    np.testing.assert_array_equal(policy["raw_action"][:], wire[:n])
    np.testing.assert_array_equal(wire, ep["online/wire_action"][:])
    decoded = decode(wire)
    np.testing.assert_array_equal(decoded, ep["executed_action"][:])
    np.testing.assert_array_equal(decoded[labels], ep["expert_recovery_action"][:][labels])

    state = ep["obs_pre/state"][:n + 1]
    offset = state[1:, :3] - ep["obs_pre/grasp_target_mount"][1:n + 1, :3, 3]
    source_trace = policy["post_observation"][:]
    door = ep["post_physics/door_joint_pos"][:]
    force = ep["post_physics/knob_contact_n"][:]
    np.testing.assert_allclose(source_trace, np.c_[offset, state[1:, 6], force[:n, -1].min(1),
                                                   door[:n, -1], wire[:n, 6]], rtol=0, atol=1e-6)
    switch = original["events"]["takeover"]
    if switch["frame"] != n or switch["checkpoint"] != ep.attrs["policy_checkpoint"]:
        raise ValueError("wrong policy checkpoint or online switch frame")
    reason = switch["reason"]
    for trace, receipt in ((source_trace, original), (replay_trace["online_post_observation"], replay)):
        if trace.shape != (n, 9) or not np.isfinite(trace).all():
            raise ValueError("incomplete live policy physics")
        first = next(((i, why) for i in range(n) if (why := trigger(trace[:i + 1], fps, open_stall_s=open_stall_s))), None)
        event = receipt["events"]["policy_failure"]
        if "open_stall_s" in ep["online"].attrs and (event["open_stall_s"] != open_stall_s or event["first_frame"] != n - 1):
            raise ValueError("source/replay stall window or first intervention frame differs from measured evidence")
        if first != (n - 1, reason) or event["reason"] != reason:
            raise ValueError("handover does not agree with the first measured policy failure")
    np.testing.assert_allclose(switch["offset_mount_xyz_m"], offset[-1], rtol=0, atol=1e-6)
    requested = np.arange(n)[::round(fps * 4 / 15)]
    requests = switch["rpc_requests"]
    np.testing.assert_allclose([r["timestamp_s"] for r in requests], requested / fps, rtol=0, atol=1e-6)
    for r, x in zip(requests, state[requested], strict=True):
        if r["state_sha256"] != hashlib.sha256(x).hexdigest():
            raise ValueError("RPC state differs from the recorded pre-action state")

    if reason in LOADED_REASONS:
        sequence = phase[np.r_[True, phase[1:] != phase[:-1]]].tolist()
        if sequence != ["policy_control", "loaded_unlock", "loaded_pull", "loaded_hold"]:
            raise ValueError("online loaded intervention must preserve preload from its switch")
        pull = np.flatnonzero(phase == "loaded_pull")[0]
        if np.any(wire[n:, 6] != 0) or np.any(force[n:pull] < 3):
            raise ValueError("bilateral load dropped before the secured pull")
    else:
        pull = np.flatnonzero(phase == "pull")[0]
        if (phase[n] != "reopen" or not np.any(phase == "recover_alignment")
                or not np.any(phase == "grasp_knob")):
            raise ValueError("failed grasp was not reopened, aligned and regrasped")
        align = phase == "recover_alignment"
        x = ep["obs_pre/state"][:, :3][align]
        goals = ep["obs_pre/grasp_target_mount"][:, :3, 3][align]
        residual = goals - x
        dist = np.linalg.norm(residual, axis=1)
        active = dist > .005
        if dist[-1] >= .004 or np.any((residual[active] * (wire[align, :3][active] - x[active])).sum(1) <= 0):
            raise ValueError("online grasp correction does not center the disturbed gripper")
    dwell = round(fps * HOLD_MARGIN_S)
    for joints in (door, replay_trace["door_joint_pos"]):
        if pull - dwell < n or not np.all(unlock_margin(joints[pull-dwell:pull])):
            raise ValueError("pull began before a continuous measured handle and latch margin")
    return dict(reason=reason, policy_frames=n, checkpoint=ep.attrs["policy_checkpoint"],
                door_offset_station_xyz_m=delta.tolist(), open_stall_s=open_stall_s,
                offset_mount_xyz_m=offset[-1].tolist(), secured_frames=dwell)
