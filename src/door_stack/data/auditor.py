"""Verify source lineage, post-action physics and independent replay at data ingress."""

import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from door_stack.contracts.pose_codec import encode
from door_stack.contracts.disturbance import displacement_m
from door_stack.contracts.outcome import validate_physics


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measured_substeps(directory, replay):
    """Read a fresh-physics replay of this source's exported actions at the same reset."""
    from door_stack.contracts.replay_substeps import verify_sidecar

    measured = verify_sidecar(
        directory,
        source_sha256=replay["source_hdf5_sha256"],
        wire_sha256=replay["exported_action_sha256"],
    )
    identity = ("source_hdf5_sha256", "exported_action_sha256", "action_source", "condition",
                "station_offset", "reset_seed", "frames")
    if (measured["frames"] != replay["frames"]
            or any(measured["replay_outcome"][key] != replay[key] for key in identity)):
        raise ValueError("independent 120 Hz replay used a different reset or action sequence")
    return measured


def require_substeps(directory, replay, fps):
    measured = measured_substeps(directory, replay)
    if measured["passed"] is not True or measured["fps"] != fps:
        raise ValueError("independent 120 Hz replay failed or used a different control rate")


def check_physics_receipt(receipt, count, fps):
    if (
        receipt["passed"] is not True
        or receipt["strict"] is not True
        or receipt["first_failure"] is not None
        or receipt["frames"] != count
        or receipt["physical"]["accepted"] is not True
        or receipt["physical"]["finite_evidence"] is not True
        or receipt["seconds_above_limit"] != 0
        or not 0 <= receipt["peak_arm_rad_s"] <= 1
        or not receipt["hold_s"] >= 1
    ):
        raise ValueError("source or independent replay failed strict contact, speed or dwell")
    validate_physics(receipt, fps)


def verify_camera_clock(wrist, ego, count):
    for ids in (wrist, ego):
        if (
            ids.shape != (count,)
            or not np.issubdtype(ids.dtype, np.integer)
            or ids[0] < 0
            or np.any(np.diff(ids.astype(np.int64)) != 1)
        ):
            raise ValueError("invalid, missing or stale camera frame")
    if not np.array_equal(wrist, ego):
        raise ValueError("wrist and ego observations come from different capture ticks")


def verify_injected_grasp(episode, names, phases):
    """Bind the requested signed mount-Z offset to the commanded miss and sensed recovery."""
    distance = displacement_m(episode.attrs["disturbance_m"])
    injected = np.flatnonzero(phases == names.index("grasp_offset"))
    recovery = np.flatnonzero(phases == names.index("recover_alignment"))
    takeover = "intervention_kind" in episode.attrs and episode.attrs["intervention_kind"] == "policy_takeover"
    if takeover:
        if distance != 0:
            raise ValueError("a policy takeover cannot declare an artificial grasp displacement")
        return distance
    if distance == 0:
        if len(injected) or len(recovery):
            raise ValueError("normal episode contains an unregistered grasp displacement or recovery")
        return distance
    approach = np.flatnonzero(phases == names.index("approach_knob"))
    if not (len(approach) and len(injected) and len(recovery)
            and approach[-1] < injected[0] and injected[-1] < recovery[0]):
        raise ValueError("injected grasp lacks a measured miss and recovery sequence")
    goals = episode["obs_pre/grasp_target_mount"]
    actions = episode["executed_action"][injected]
    # The injection holds the target acquired at the start of approach, encoded by pose_action in float32.
    expected_z = np.float32(goals[approach[0], 2, 3] + distance)
    entry = recovery[0]
    measured_z = episode["obs_pre/state"][entry, 2] - goals[entry, 2, 3]
    close = injected[actions[:, 7] <= .014]
    if (not np.all(actions[:, 2] == expected_z) or not np.isfinite(measured_z)
            or np.sign(measured_z) != np.sign(distance)):
        raise ValueError("signed mount-Z displacement contradicts commanded or measured grasp offset")
    if not len(close):
        raise ValueError("injected grasp has no close command")
    forces = episode["post_physics/knob_contact_n"][close[-1], -1]
    if not np.isfinite(forces).all() or np.min(forces) >= 3:
        raise ValueError("injected grasp did not produce a failed bilateral close")
    return distance


def verify_recovery_alignment(episode, recovery, original, replay):
    """The labelled action must be the correction executed and independently replayed."""
    if (not recovery.any() or original["recovery_passed"] is not True
            or replay["recovery_passed"] is not True):
        raise ValueError("recovery lacks qualified source or independent replay evidence")
    state = episode["obs_pre/state"][:][recovery, :3]
    goals = episode["obs_pre/grasp_target_mount"][:][recovery, :3, 3]
    expert = episode["expert_recovery_action"][:][recovery]
    error, correction = goals - state, expert[:, :3] - state
    magnitude = np.linalg.norm(error, axis=1)
    material = magnitude > .005
    if (not episode["expert_label_valid"][:][recovery].all()
            or not np.array_equal(expert, episode["executed_action"][:][recovery])
            or not np.isfinite([error, correction]).all() or magnitude[0] < .012 or magnitude[-1] >= .004
            or np.any(np.sum(error[material] * correction[material], axis=1) <= 0)):
        raise ValueError("recovery label fails measured disturbed-state alignment")


def columns(episode, stations, replay, replay_trace):
    source = episode.attrs["source_id"]
    offset = np.asarray(episode.attrs["station_offset"])
    split = episode.attrs["split"]
    (station,) = [s for s in stations["stations"][split] if s["source"] == source]
    parents = (
        json.loads(episode.attrs["parent_sources_json"])
        if "parent_sources_json" in episode.attrs
        else []
    )
    allowed = {s["source"] for s in stations["stations"][split]}
    if any(p not in allowed for p in parents) or source in parents:
        raise ValueError("augmentation lineage crosses the station split or cycles")
    if not np.array_equal(offset, station["offset"]):
        raise ValueError("station geometry differs from preregistered source")
    if replay["source_hdf5_sha256"] != file_digest(episode.file.filename):
        raise ValueError("independent replay refers to a different recording")
    wire_path = Path(episode.file.filename).parent / "wire_actions.npy"
    if replay["exported_action_sha256"] != file_digest(wire_path):
        raise ValueError("decoded-action replay refers to a different wire export")
    wire = np.load(wire_path, allow_pickle=False)
    count = len(episode["executed_action"])
    original = json.loads((Path(episode.file.filename).parent / "result.json").read_text())
    fps = int(episode.attrs["fps"])
    check_physics_receipt(original, count, fps)
    check_physics_receipt(replay, count, fps)
    if episode.attrs["diagnostic_only"] or not episode.attrs["strict"]:
        raise ValueError("training export requires qualified RGB supervision")
    if fps not in (15, 30) or count < fps:
        raise ValueError("unknown action period or incomplete 1 s hold")
    if (
        replay["action_source"] != "decoded_export"
        or replay["frames"] != count
        or not replay["passed"]
    ):
        raise ValueError("independent decoded-action physics replay failed")
    if replay["reset_seed"] != episode.attrs["reset_seed"]:
        raise ValueError("replay reset differs from the source")
    state = episode["obs_pre/state"][:]
    actual = episode["executed_action"][:]
    expert = episode["expert_recovery_action"][:]
    labels = episode["expert_label_valid"][:]
    if labels.dtype != bool or labels.shape != (count,) or not labels.any():
        raise ValueError("expert label mask must identify valid supervision steps")
    recovery = episode["recovery_label_valid"][:]
    if recovery.dtype != bool or recovery.shape != labels.shape or np.any(recovery & ~labels):
        raise ValueError("recovery label is invalid for an unsupervised observation")
    if state.shape != (count, 13) or not np.isfinite(state).all() or expert.shape != (count, 8):
        raise ValueError("invalid pre-action state or supervision dimensions")
    if np.any(~np.isnan(expert[~labels])):
        raise ValueError("masked intervention contains an unverified expert command")
    names = json.loads(episode.attrs["phase_names"])
    phases = episode["phase_id"][:]
    if np.any((phases < 0) | (phases >= len(names))) or phases.shape != (count,):
        raise ValueError("invalid feedback phase timeline")
    loaded = (
        "intervention_kind" in episode.attrs
        and episode.attrs["intervention_kind"] == "loaded_takeover"
    )
    online = "intervention_kind" in episode.attrs and episode.attrs["intervention_kind"] == "online_dagger"
    if online != ("policy_control" in names and "online" in episode):
        raise ValueError("misclassified online policy source")
    if loaded != ("policy_prefix" in names or "loaded" in episode):
        raise ValueError("misclassified recorded policy prefix")
    if wire.dtype != np.float32:
        raise ValueError("wire actions require float32")
    action = np.full((count, 7), np.nan, dtype=np.float32)
    if loaded:
        from .loaded_takeover import verify

        provenance = verify(
            episode, wire, names, phases, labels, recovery, original, replay, replay_trace
        )
        executed = wire
        action[labels] = wire[labels]
    elif online:
        from door_stack.contracts.takeover import recorded_door_offset, training_door_offset
        from .takeover import verify_online

        training_door_offset(recorded_door_offset(episode["online"]), offset,
                             stations["config"]["bounds"]["training"])

        provenance = verify_online(episode, wire, names, phases, labels, recovery, original, replay, replay_trace, fps, stations["config"])
        executed = wire
        action[labels] = wire[labels]
    else:
        if np.any(labels & (phases == names.index("grasp_offset"))) or not np.array_equal(
            recovery, phases == names.index("recover_alignment")
        ):
            raise ValueError("supervision mask disagrees with the executed recovery phases")
        policy_rows = (
            np.flatnonzero(phases == names.index("policy_approach"))
            if "policy_approach" in names
            else np.array([], dtype=int)
        )
        is_takeover = (
            "intervention_kind" in episode.attrs
            and episode.attrs["intervention_kind"] == "policy_takeover"
        )
        if bool(len(policy_rows)) != is_takeover:
            raise ValueError("misclassified live policy intervention")
        distance = verify_injected_grasp(episode, names, phases)
        if is_takeover:
            from .takeover import verify

            verify(episode, policy_rows, labels, original, replay, replay_trace, fps)
        if is_takeover or distance != 0:
            verify_recovery_alignment(episode, recovery, original, replay)
        elif original["recovery_passed"] is not False or replay["recovery_passed"] is not False:
            raise ValueError("normal episode has a mismatched recovery receipt")
        action[labels] = encode(expert[labels])
        executed = encode(actual)
        np.testing.assert_array_equal(wire, executed)
    if np.any(np.abs(action[:, 6] - 0.022) > 0.022001) or np.any(
        np.abs(executed[:, 6] - 0.022) > 0.022001
    ):
        raise ValueError("gripper command outside physical travel")
    pre = episode["obs_pre/timestamp_s"][:]
    substeps = 120 // fps
    post = episode["post_physics/timestamp_s"][:]
    np.testing.assert_allclose(pre, np.arange(count) / fps, rtol=0, atol=5e-6)
    np.testing.assert_allclose(
        post, pre[:, None] + np.arange(1, substeps + 1) / 120, rtol=0, atol=5e-6
    )
    vel = episode["post_physics/arm_velocity"][:]
    if vel.shape != (count, substeps, 6) or not np.isfinite(vel).all() or np.max(abs(vel)) > 1:
        raise ValueError("120 Hz arm-speed gate failed")
    replay_velocity = replay_trace["arm_velocity"]
    if (
        replay_velocity.shape != vel.shape
        or not np.isfinite(replay_velocity).all()
        or np.max(abs(replay_velocity)) > 1
    ):
        raise ValueError("independent replay violated the measured 120 Hz speed limit")
    compare = replay_trace["input_action"]
    if compare.shape != actual.shape:
        raise ValueError("replay action length/dimension mismatch")
    np.testing.assert_allclose(
        compare[:, [0, 1, 2, 7]], actual[:, [0, 1, 2, 7]], atol=1e-6, rtol=0
    )
    r = Rotation.from_quat(compare[:, 3:7]).inv() * Rotation.from_quat(actual[:, 3:7])
    angular_error = r.magnitude()
    if angular_error.max() > 1e-6:
        raise ValueError("replay orientation differs from exported executed pose")
    door = episode["post_physics/door_joint_pos"][:]
    if (
        door.shape != (count, substeps, 3)
        or not np.isfinite([door, replay_trace["door_joint_pos"]]).all()
    ):
        raise ValueError("missing post-physics or replay door states")
    contacts = episode["post_physics/knob_contact_n"][:]
    if contacts.shape != (count, substeps, 2) or not np.isfinite(contacts).all():
        raise ValueError("invalid paired finger contact observations")
    close = np.flatnonzero((executed[:-1, 6] > 0.014) & (executed[1:, 6] <= 0.014)) + 1
    grasp = np.flatnonzero((contacts >= 3).all(axis=2).any(axis=1))
    unlock = np.flatnonzero(
        ((door[:, :, 1] >= np.deg2rad(43.5)) & (door[:, :, 2] >= 0.0154)).any(axis=1)
    )
    gap = np.flatnonzero((door[:, :, 0] >= np.deg2rad(10)).any(axis=1))
    if not (
        len(close)
        and len(grasp)
        and len(unlock)
        and len(gap)
        and close[0] <= grasp[0] < unlock[0] < gap[0]
        and door[-1, -1, 0] > np.deg2rad(29)
    ):
        raise ValueError("gripper/grasp/unlock/gap sequence failed")
    first_gap_tick = np.flatnonzero(door[:, :, 0].ravel() >= np.deg2rad(10))[0]
    if np.any(contacts.reshape(-1, 2)[first_gap_tick:] < 3):
        raise ValueError("lost bilateral grip after the first opening gap at a 120 Hz physics step")
    result = dict(
        source_id=source,
        parent_source_ids=parents,
        split=split,
        station_offset=offset.tolist(),
        fps=fps,
        reset_seed=int(episode.attrs["reset_seed"]),
        frames=count,
        close_frames=close.tolist(),
        first_grasp=int(grasp[0]),
        first_unlock=int(unlock[0]),
        first_gap=int(gap[0]),
        max_executed_replay_xyz_error_m=float(
            np.linalg.norm(compare[:, :3] - actual[:, :3], axis=1).max()
        ),
        max_executed_replay_orientation_error_rad=float(angular_error.max()),
        max_executed_replay_gripper_error_m=float(abs(compare[:, 7] - actual[:, 7]).max()),
        replay_arm_velocity_rmse_rad_s=np.sqrt(
            np.mean((vel - replay_velocity) ** 2, axis=(0, 1))
        ).tolist(),
        replay_door_rmse=np.sqrt(
            np.mean((door - replay_trace["door_joint_pos"]) ** 2, axis=(0, 1))
        ).tolist(),
        recovery_frames=int(np.sum(episode["recovery_label_valid"][:])),
        peak_arm_speed=float(abs(vel).max()),
    )
    if loaded:
        result["loaded_takeover"] = provenance
    if online:
        result["online_dagger"] = provenance
    verify_camera_clock(
        episode["obs_pre/wrist_frame_id"][:], episode["obs_pre/ego_frame_id"][:], count
    )
    return state.astype("float32"), action, executed, result
