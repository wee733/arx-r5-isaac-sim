"""Admit a measured policy prefix followed by a live, loaded door recovery."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from door_stack.contracts.outcome import validate_physics
from door_stack.contracts.pose_codec import decode
from door_stack.contracts.replay_substeps import metrics

from .fingerprint import file_digest

PHASES = ("policy_prefix", "loaded_unlock", "loaded_pull", "loaded_hold")


def intervals(names, phases, labels, recovery, fps):
    if len(set(names)) != len(names):
        raise ValueError("duplicate loaded phase name")
    starts = np.r_[0, np.flatnonzero(np.diff(phases)) + 1]
    if tuple(names[phases[i]] for i in starts) != PHASES:
        raise ValueError("missing, repeated or reordered loaded phase")
    _, switch, pull, hold = map(int, starts)
    frames = np.arange(len(phases))
    if (
        not np.array_equal(labels, frames >= switch)
        or not np.array_equal(recovery, (frames >= switch) & (frames < pull))
        or len(phases) - hold < fps
    ):
        raise ValueError("loaded expert supervision, recovery mask or hold duration differs")
    return switch, pull, hold


def match_forces(actual, expected):
    """Only already-loaded right-knob float32 norms varied across qualified native runs."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    if (
        actual.shape != expected.shape
        or actual.ndim != 2
        or actual.shape[1] != 2
        or not np.isfinite([actual, expected]).all()
        or np.any(actual < 0)
        or np.any(expected < 0)
    ):
        raise ValueError("invalid measured finger forces")
    a, b = actual.astype(np.float32), expected.astype(np.float32)
    if not np.array_equal(a, actual) or not np.array_equal(b, expected):
        raise ValueError("finger norms differ from native precision")
    changed = a != b
    ulps = np.abs(a.view(np.uint32).astype(np.int64) - b.view(np.uint32).astype(np.int64))
    if (
        changed[:, 0].any()
        or np.any(changed & ((a < 3) | (b < 3)))
        or np.any(ulps > 2)
        or np.any(abs(a.astype(float) - b) > 7.62939453125e-6)
    ):
        raise ValueError("finger observations differ from qualified loaded physics")


def match_finger_vectors(actual, expected):
    """Compare the freshly replayed prefix with the independent native qualification."""
    if actual.dtype != np.float32 or expected.dtype != np.float32:
        raise ValueError("loaded finger vectors must use native float32 precision")
    np.testing.assert_array_equal(actual[:, 0], expected[:, 0])
    np.testing.assert_array_equal(actual[:, 1, 1], expected[:, 1, 1])
    a, b = actual[:, 1, 0], expected[:, 1, 0]
    norms = [np.linalg.norm(x[:, :, 0], axis=-1) for x in (actual, expected)]
    match_forces(*norms)
    loaded = (norms[0][:, 1] >= 3) & (norms[1][:, 1] >= 3)
    np.testing.assert_array_equal(a[~loaded], b[~loaded])
    if np.any(np.abs(a.astype(float) - b) > 3.814697265625e-6):
        raise ValueError("loaded finger vectors exceed the measured force difference")
    np.testing.assert_array_max_ulp(a, b, maxulp=2)


def verify_loaded_motion(wire, bounds, door, force, fps):
    switch, pull, hold = bounds
    n = 120 // fps
    if (
        door.shape != (len(wire) * n, 3)
        or force.shape != (len(door), 2)
        or not np.isfinite(door).all()
        or not np.isfinite(force).all()
    ):
        raise ValueError("invalid 120 Hz loaded door or finger samples")
    unlocked = (door[:, 1] >= np.deg2rad(43.5)) & (door[:, 2] >= 0.0154)
    gap = door[:, 0] >= np.deg2rad(10)
    unlock_ticks, gap_ticks = np.flatnonzero(unlocked), np.flatnonzero(gap)
    entry = switch * n - 1
    if (
        door[entry, 0] <= np.deg2rad(0.2)
        or np.any(force[entry:] < 3)
        or not len(unlock_ticks)
        or unlock_ticks[0] // n != pull - 1
        or not len(gap_ticks)
        or not pull <= gap_ticks[0] // n < hold
        or np.any(door[hold * n :, 0] <= np.deg2rad(29))
    ):
        raise ValueError("loaded entry, continuous grasp, unlock, gap or dwell failed")
    # The registered recovery turns about tool-local X under preload until the measured unlock.
    # A copied or static policy label can keep the gripper closed without commanding this turn.
    turns = wire[switch:pull]
    before = wire[switch - 1]
    rot = Rotation.from_rotvec(before[3:6].astype(float)).inv() * Rotation.from_rotvec(
        turns[:, 3:6].astype(float)
    )
    axes = rot.as_rotvec()
    if (
        np.any(wire[switch - 1 :, 6] != 0)
        or np.any(turns[:, :3] != before[:3])
        or np.any(abs(axes[:, 1:]) > 1e-6)
        or np.any(np.diff(np.r_[0.0, axes[:, 0]]) >= 0)
        or np.any(wire[hold:] != wire[hold - 1])
    ):
        raise ValueError("loaded correction must actively turn the grasped knob, pull and hold")


def read_json(path):
    return json.loads(path.read_text())


def camera_parity(ep, source_video, frames, fps):
    import av
    from PIL import Image

    cameras = ("wrist", "ego")
    samples = []
    with av.open(str(source_video)) as movie:
        (stream,) = movie.streams.video
        if stream.average_rate != fps:
            raise ValueError("policy video and recorded camera clock differ")
        for i, video_frame in enumerate(movie.decode(stream)):
            if i == frames:
                break
            reference = video_frame.to_image()
            width, height = reference.width // 2, reference.height
            source, recorded = [], []
            for j, camera in enumerate(cameras):
                view = reference.crop((j * width, 0, (j + 1) * width, height))
                with Image.open(BytesIO(ep[f"obs_pre/{camera}_rgb"][i].tobytes())) as image:
                    if image.mode != "RGB" or image.size != view.size:
                        raise ValueError("policy and recorded camera layout differ")
                    recorded.append(
                        np.asarray(image.resize((64, 48), Image.Resampling.BOX), dtype=np.int16)
                    )
                source.append(
                    np.asarray(view.resize((64, 48), Image.Resampling.BOX), dtype=np.int16)
                )
            distances = np.mean(np.abs(np.asarray(recorded)[:, None] - source), axis=(2, 3, 4))
            if np.any(distances.diagonal() >= distances[:, ::-1].diagonal()):
                raise ValueError("loaded policy prefix lost its wrist or ego camera identity")
            samples.append(distances.diagonal())
    if len(samples) != frames:
        raise ValueError("original policy video ends before intervention")
    return {
        "frames_compared": frames,
        "thumbnail_shape": [48, 64, 3],
        "mean_rgb_absolute_difference_8bit": dict(
            zip(cameras, np.mean(samples, axis=0).tolist(), strict=True)
        ),
    }


def verify_origin(ep, directory, bounds, wire, raw):
    reg = ep["loaded"].attrs
    origin_path, qualification_path = map(Path, (reg["policy_origin"], reg["qualified_attempt"]))
    if origin_path.is_absolute() or qualification_path.is_absolute():
        raise ValueError("loaded provenance paths must be relative to the raw experiment")
    origin, attempt = directory / origin_path, directory / qualification_path
    registered = read_json(attempt.parents[1] / "inputs.json")
    ready = read_json(attempt.parents[1] / "ready.json")
    runtime = read_json(origin.parents[1] / "runtime.json")
    pin = read_json(Path(__file__).resolve().parents[3] / "dependencies/autodata.lock.json")
    origin_row = read_json(origin / "result.json")
    qualification = read_json(attempt / "replay/result.json")
    ref_path = attempt.parents[1] / "prefix-reference.npz"
    checkpoint = reg["checkpoint_id"]
    if not (
        file_digest(attempt.parents[1] / "inputs.json")
        == reg["inputs_sha256"]
        == ready["script_sha256"]["inputs.json"]
        and reg["source_commit"]
        == registered["source_commit"]
        == ready["source"]
        == runtime["physics_commit"]
        and reg["source_fork"] == registered["source_fork"] == pin["source"]["commit"]
        and reg["source_image"] == registered["image"] == ready["image"] == qualification["image"]
        and file_digest(origin / "result.json")
        == reg["source_receipt_sha256"]
        == registered["source_receipt_sha256"]
        and file_digest(origin / "physical.npz")
        == reg["source_physical_sha256"]
        == registered["source_artifacts"]["physical.npz"]
        == origin_row["evidence_sha256"]["physical.npz"]
        and file_digest(origin / "rollout.mp4")
        == registered["source_artifacts"]["rollout.mp4"]
        == origin_row["evidence_sha256"]["rollout.mp4"]
        and file_digest(attempt / "replay/result.json") == reg["qualification_sha256"]
        and file_digest(ref_path)
        == reg["reference_sha256"]
        == qualification["reference_sha256"]
        == registered["reference_sha256"]
        and checkpoint == origin_row["checkpoint"] == registered["policy_checkpoint"]
    ):
        raise ValueError("loaded source, checkpoint, reference or qualification digest differs")
    if not (
        reg["prefix_mode"] == "recorded_policy_wire"
        and reg["prefix_frames"] == bounds[0]
        and ep.attrs["split"] == origin_row["split"] == "training"
        and origin_row["embodiment"] == "fixed"
        and ep.attrs["source_id"]
        == origin_row["station_id"]
        == qualification["station"]
        == registered["station"]
        and ep.attrs["reset_seed"]
        == origin_row["reset_seed"]
        == qualification["seed"]
        == registered["seed"]
        and ep.attrs["condition"]
        == origin_row["condition"]
        == qualification["condition"]
        == registered["condition"]
        == "B"
        and list(ep.attrs["station_offset"])
        == origin_row["station_offset"]
        == qualification["offset"]
        == registered["offset"]
        and qualification["stage"] == "replay"
        and qualification["status"] == "strict_independent_replay"
    ):
        raise ValueError("loaded evidence belongs to another station, policy, phase or reset")
    qdir = attempt / "replay"
    for name, field in (
        ("wire.npy", "wire_sha256"),
        ("physics_120hz.npz", "physics_sha256"),
        ("phase.npy", "phase_sha256"),
    ):
        if file_digest(qdir / name) != qualification[field]:
            raise ValueError("independent qualification artifacts differ from receipt")
    with np.load(qdir / "physics_120hz.npz", allow_pickle=False) as trace:
        ticks = bounds[0] * 4
        match_finger_vectors(raw["finger_contacts"][:ticks], trace["finger_contacts"][:ticks])
        measured = metrics(
            dict(trace), 30, qualification["wire_sha256"], qualification["physical_outcome"]
        )
    if measured != qualification["raw_substep_verdict"] or measured["passed"] is not True:
        raise ValueError("prior independent loaded qualification failed")
    count = bounds[0]
    if (
        registered["entry"]["frame"] != count - 1
        or registered["entry"]["tick"] != count * 4
        or qualification["physical_outcome"]["phases"][1]
        != {"name": "loaded_unlock", "start_frame": count}
    ):
        raise ValueError("loaded intervention frame differs from qualified entry")
    with (
        np.load(origin / "physical.npz", allow_pickle=False) as source,
        np.load(ref_path, allow_pickle=False) as ref,
    ):
        controls = source["control"][:count]
        validate_physics(origin_row, 30)
        if origin_row["strict"] or origin_row["first_failure"]["frame"] < count:
            raise ValueError("missing failed policy continuation after the loaded prefix")
        safety = source["safety_120hz"]
        if safety.shape != (origin_row["frames"] * 4, 8) or not np.isfinite(safety).all():
            raise ValueError("original policy has incomplete 120 Hz physical evidence")
        original_gap = np.flatnonzero(safety[:, 5] >= np.deg2rad(10))
        original_unlock = np.flatnonzero(
            (safety[:, 6] >= np.deg2rad(43.5)) & (safety[:, 7] >= 0.0154)
        )
        if len(original_unlock) and (
            not len(original_gap) or original_unlock[0] < original_gap[0]
        ):
            raise ValueError(
                "the original unassisted policy already unlocked before its first gap"
            )
        native = safety[: 4 * count]
        np.testing.assert_array_equal(controls[:, 0], np.arange(count))
        np.testing.assert_array_equal(controls[:, 1], controls[:, 8])
        np.testing.assert_array_equal(controls[:, 2:9], wire[:count])
        np.testing.assert_array_equal(ref["wire"], wire[:count])
        np.testing.assert_array_equal(native, ref["safety"])
        np.testing.assert_array_equal(native[:, 0], np.arange(1, 4 * count + 1))
        np.testing.assert_array_equal(
            np.linalg.norm(raw["arm_contacts"][: 4 * count], axis=-1).max(axis=1), native[:, 1]
        )
        np.testing.assert_array_equal(raw["camera_clearance"][: 4 * count], native[:, 2])
        np.testing.assert_array_equal(
            native[:, 5:8], ep["post_physics/door_joint_pos"][:count].reshape(-1, 3)
        )
        match_forces(ep["post_physics/knob_contact_n"][:count].reshape(-1, 2), native[:, 3:5])
        np.testing.assert_array_equal(source["arm_vel_120hz"][: 4 * count], ref["velocity"])
        np.testing.assert_array_equal(
            ref["velocity"], ep["post_physics/arm_velocity"][:count].reshape(-1, 6)
        )
        np.testing.assert_array_equal(source["observation_state"][:count], ref["state"])
        np.testing.assert_array_equal(ep["obs_pre/state"][:count], ref["state"])
        frames = np.column_stack(
            [ep[f"obs_pre/{camera}_frame_id"][:count] for camera in ("wrist", "ego")]
        )
        np.testing.assert_array_equal(frames, source["wrist_ego_frame_ids"][:count])
    evidence = {
        key: reg[key]
        for key in (
            "inputs_sha256",
            "source_commit",
            "source_fork",
            "source_image",
            "checkpoint_id",
            "source_receipt_sha256",
            "source_physical_sha256",
            "qualification_sha256",
            "reference_sha256",
            "prefix_mode",
        )
    }
    evidence["original_policy_failure"] = origin_row["first_failure"]
    evidence["original_first_gap_tick"] = int(original_gap[0] + 1) if len(original_gap) else None
    evidence["original_first_unlock_tick"] = (
        int(original_unlock[0] + 1) if len(original_unlock) else None
    )
    evidence["policy_video_sha256"] = registered["source_artifacts"]["rollout.mp4"]
    evidence["camera_parity"] = camera_parity(ep, origin / "rollout.mp4", count, ep.attrs["fps"])
    return evidence


def verify(ep, wire, names, phases, labels, recovery, original, replay, replay_trace):
    directory = Path(ep.file.filename).parent
    fps = ep.attrs["fps"]
    if fps != 30 or ep.attrs["disturbance_m"] != 0 or wire.shape != (len(phases), 7):
        raise ValueError(
            "loaded trial requires unperturbed fixed B control and one wire action per frame"
        )
    bounds = intervals(names, phases, labels, recovery, fps)
    switch, pull, hold = bounds
    timeline = [
        {"name": name, "start_frame": i} for name, i in zip(PHASES, (0, *bounds), strict=True)
    ]
    for receipt in (original, replay):
        if (
            receipt["recovery_passed"] is not True
            or receipt["recovery_requested"] is not True
            or receipt["phases"] != timeline
            or receipt["reset_seed"] != ep.attrs["reset_seed"]
            or receipt["condition"] != ep.attrs["condition"]
            or receipt["station_offset"] != list(ep.attrs["station_offset"])
        ):
            raise ValueError(
                "loaded recovery and independent replay receipts disagree with the source timeline"
            )
    np.testing.assert_array_equal(wire, ep["loaded/wire_action"][:])
    actual = ep["executed_action"][:]
    np.testing.assert_array_equal(decode(wire), actual)
    np.testing.assert_array_equal(ep["expert_recovery_action"][:][labels], actual[labels])
    np.testing.assert_array_equal(replay_trace["input_action"], actual)
    source_door = ep["post_physics/door_joint_pos"][:].reshape(-1, 3)
    source_force = ep["post_physics/knob_contact_n"][:].reshape(-1, 2)
    verify_loaded_motion(wire, bounds, source_door, source_force, fps)
    with np.load(directory / "replay_120hz.npz", allow_pickle=False) as raw:
        evidence = verify_origin(ep, directory, bounds, wire, raw)
        np.testing.assert_array_equal(raw["wire_action"], wire)
        np.testing.assert_array_equal(raw["tick"], np.arange(1, len(wire) * 4 + 1))
        np.testing.assert_array_equal(
            raw["door_joint_pos"], replay_trace["door_joint_pos"].reshape(-1, 3)
        )
        np.testing.assert_array_equal(
            raw["arm_velocity"], replay_trace["arm_velocity"].reshape(-1, 6)
        )
        np.testing.assert_array_equal(raw["door_joint_pos"], source_door)
        np.testing.assert_array_equal(
            raw["arm_velocity"], ep["post_physics/arm_velocity"][:].reshape(-1, 6)
        )
        replay_force = np.linalg.norm(raw["finger_contacts"][:, :, 0], axis=-1)
        match_forces(replay_force, source_force)
        verify_loaded_motion(wire, bounds, raw["door_joint_pos"], replay_force, fps)
    return dict(
        **evidence, policy_frames=switch, recovery_interval=[switch, pull], hold_frame=hold
    )
