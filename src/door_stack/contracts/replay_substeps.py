"""Recompute the strict physics gates from independent 120 Hz action replay evidence."""
import hashlib
import io
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from .outcome import STRICT_THRESHOLDS, validate_physics
from .pose_codec import decode


def raw_knob_hold(hinge_rad, knob_force_n):
    hinge = np.asarray(hinge_rad)
    force = np.asarray(knob_force_n)
    if (hinge.ndim != 1 or len(hinge) == 0 or force.shape != (len(hinge), 2)
            or not np.isfinite(hinge).all() or not np.isfinite(force).all() or np.any(force < 0)):
        raise ValueError("invalid 120 Hz hinge/finger samples")
    gaps = np.flatnonzero(hinge >= np.deg2rad(STRICT_THRESHOLDS["knob_gap_angle_deg"]))
    gap_tick = int(gaps[0]) + 1 if gaps.size else None
    lost = np.empty(0, dtype=int)
    if gap_tick is not None:
        lost = np.flatnonzero((force[gap_tick - 1:] < STRICT_THRESHOLDS["finger_force_n"]).any(axis=1))
    return dict(samples=len(hinge), first_gap_tick=gap_tick,
                first_loss_tick=gap_tick + int(lost[0]) if lost.size else None)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metrics(data, fps, wire_sha256, outcome):
    wire, action = data["wire_action"], data["input_action"]
    if wire.dtype != np.float32 or wire.ndim != 2 or wire.shape[1] != 7 or fps not in (15, 30):
        raise ValueError("invalid model-facing action or policy frequency")
    encoded = io.BytesIO()
    np.save(encoded, wire, allow_pickle=False)
    if hashlib.sha256(encoded.getvalue()).hexdigest() != wire_sha256:
        raise ValueError("physics trace corresponds to different wire actions")
    np.testing.assert_array_equal(action, decode(wire))
    frames = len(wire)
    ticks = frames * (120 // fps)
    if not np.array_equal(data["tick"], np.arange(1, ticks + 1)):
        raise ValueError("missing, reordered or extra replay substeps")
    required_shapes = dict(arm_velocity=(ticks, 6), door_joint_pos=(ticks, 3),
                           finger_contacts=(ticks, 2, 2, 3), camera_clearance=(ticks,))
    for key, shape in required_shapes.items():
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f"invalid independent physics trace: {key}")
    arms = data["arm_contacts"]
    if arms.ndim != 3 or arms.shape[0] != ticks or arms.shape[1] < 1 or arms.shape[2] != 3 or not np.isfinite(arms).all():
        raise ValueError("invalid 120 Hz arm contact vectors")
    door = data["door_joint_pos"]
    fingers = data["finger_contacts"][:, :, 0]
    force = np.linalg.norm(fingers, axis=-1)
    hold = raw_knob_hold(door[:, 0], force)
    speed = np.max(np.abs(data["arm_velocity"]), axis=1)
    arm = np.max(np.linalg.norm(arms, axis=-1), axis=1)
    clearance = data["camera_clearance"]
    bad = np.flatnonzero((speed > 1) | (arm > STRICT_THRESHOLDS["max_arm_contact_n"])
                         | (clearance < STRICT_THRESHOLDS["min_camera_clearance_m"]))
    first = [int(bad[0]) + 1] if bad.size else []
    if hold["first_loss_tick"] is not None:
        first.append(hold["first_loss_tick"])
    if outcome["frames"] != frames or outcome["physical"]["knob_hold_120hz"] != hold:
        raise ValueError("physics receipt and raw trace disagree on duration or grasp loss")
    if outcome["passed"]:
        validate_physics(outcome, fps)
        substeps = 120 // fps
        sampled = np.arange(substeps - 1, ticks, substeps)
        post_door, post_force = door[sampled], force[sampled]
        grasp = np.flatnonzero((post_force >= STRICT_THRESHOLDS["finger_force_n"]).all(axis=1))
        unlock = np.flatnonzero((post_door[:, 1] >= np.deg2rad(STRICT_THRESHOLDS["unlock_handle_angle_deg"]))
                               & (post_door[:, 2] >= STRICT_THRESHOLDS["unlock_latch_m"]))
        if not (len(grasp) and len(unlock) and hold["first_gap_tick"] is not None
                and grasp[0] < unlock[0] < (hold["first_gap_tick"] - 1) // substeps):
            raise ValueError("raw physics disagrees with grasp, unlock and gap order")
        opposing = np.einsum("ij,ij->i", fingers[sampled, 0], fingers[sampled, 1]) < 0
        post_held = (post_door[:, 0] > np.deg2rad(29)) & (post_force >= 3).all(axis=1) & opposing
        misses = np.flatnonzero(~post_held)
        trailing_hold = frames - (int(misses[-1]) + 1) if misses.size else frames
        if trailing_hold < fps or outcome["hold_s"] > trailing_hold / fps + 1e-8:
            raise ValueError("reported dwell exceeds the measured held-open duration")
    final = bool(door[-1, 0] > np.deg2rad(29) and np.all(force[-1] >= 3)
                 and np.dot(fingers[-1, 0], fingers[-1, 1]) < 0)
    passed = bool(outcome["passed"] and final and hold["first_gap_tick"] is not None and not first)
    return dict(passed=passed, frames=frames, fps=fps, physics_hz=120, knob_hold_120hz=hold,
                peak_arm_rad_s=float(speed.max()), max_arm_contact_n=float(arm.max()),
                min_camera_clearance_m=float(clearance.min()), final_door_deg=float(np.rad2deg(door[-1, 0])),
                overspeed_duration_s=float(np.sum(speed > 1) / 120),
                first_failure_tick=min(first) if first else None if passed else ticks)


def write_sidecar(directory, data, fps, original_sha, wire_sha, outcome):
    directory = Path(directory)
    name = directory / "replay_120hz.npz"
    receipt = directory / "replay_120hz.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    summary = metrics(data, fps, wire_sha, outcome)
    temporary = name.with_name(f".{name.name}.{uuid4().hex}")
    with temporary.open("xb") as stream:
        np.savez_compressed(stream, source_hdf5_sha256=np.array(original_sha),
                            exported_action_sha256=np.array(wire_sha), **data)
    receipt_data = dict(version=1, source_hdf5_sha256=original_sha, exported_action_sha256=wire_sha,
                        trace_sha256=_digest(temporary), replay_outcome=outcome, **summary)
    temporary.replace(name)
    staging = receipt.with_name(f".{receipt.name}.{uuid4().hex}")
    staging.write_text(json.dumps(receipt_data, indent=2, allow_nan=False) + "\n")
    staging.replace(receipt)
    return receipt_data


def verify_sidecar(directory, *, source_sha256, wire_sha256):
    directory = Path(directory)
    row = json.loads((directory / "replay_120hz.json").read_text())
    trace = directory / "replay_120hz.npz"
    if (row["version"] != 1 or row["source_hdf5_sha256"] != source_sha256
            or row["exported_action_sha256"] != wire_sha256 or row["trace_sha256"] != _digest(trace)):
        raise ValueError(f"120 Hz replay artifact bytes/identity disagree in {directory}")
    with np.load(trace, allow_pickle=False) as data:
        if (data["source_hdf5_sha256"].item() != source_sha256
                or data["exported_action_sha256"].item() != wire_sha256):
            raise ValueError("120 Hz raw physics/reset evidence belongs to a different source or export")
        observed = metrics(dict(data), row["fps"], wire_sha256, row["replay_outcome"])
    if any(row[key] != value for key, value in observed.items()):
        raise ValueError(f"120 Hz replay verdict differs from raw contact and action evidence in {directory}")
    return row
