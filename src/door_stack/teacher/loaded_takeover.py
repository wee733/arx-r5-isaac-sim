"""Replay a qualified training-policy prefix and continue from measured bilateral load."""
from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from door_stack.contracts.outcome import STRICT_THRESHOLDS, validate_physics
from door_stack.contracts.pose_codec import decode, encode
from door_stack.contracts.takeover import unlock_margin
from door_stack.data.fingerprint import file_digest
from .feedback_expert import EpisodeRejected, interpolate, pose_action
from .recording import Trial, append


LOADED_PHASES = ("policy_prefix", "loaded_unlock", "loaded_pull", "loaded_hold")


def read_json(path):
    return json.loads(path.read_text())


def strictly_unlocked(door):
    return ((door[..., 1] >= np.deg2rad(STRICT_THRESHOLDS["unlock_handle_angle_deg"]))
            & (door[..., 2] >= STRICT_THRESHOLDS["unlock_latch_m"]))


def same_finger_forces(measured, expected, *, loaded, max_newtons):
    """Qualified 0414 native precision. Only already-loaded float32 contacts can vary."""
    if (measured.dtype != np.float32 or expected.dtype != np.float32
            or not np.isfinite(measured).all() or not np.isfinite(expected).all()):
        return False
    def ordered(values):
        magnitude = values.view(np.uint32).astype(np.int64) & 0x7fffffff
        return np.where(np.signbit(values), -magnitude, magnitude)
    delta = np.abs(measured.astype(float) - expected)
    return (not np.any((delta > 0) & ~loaded) and np.all(delta <= max_newtons)
            and np.all(np.abs(ordered(measured) - ordered(expected)) <= 2))


@dataclass
class LoadedPrefix:
    inputs: dict
    origin: Path
    attempt: Path
    native: dict
    qualification_digest: str
    source_forces: np.ndarray
    inputs_digest: str

    @classmethod
    def load(cls, attempt, origin, stations):
        evidence = attempt.parent.parent
        inputs = read_json(evidence / "inputs.json")
        ready = read_json(evidence / "ready.json")
        lock = read_json(Path(__file__).resolve().parents[3] / "dependencies/autodata.lock.json")
        inputs_digest = file_digest(evidence / "inputs.json")
        policy_runtime = read_json(origin.parents[1] / "runtime.json")
        if (inputs_digest != ready["script_sha256"]["inputs.json"]
                or inputs["source_commit"] != ready["source"] or inputs["source_commit"] != policy_runtime["physics_commit"]
                or inputs["image"] != ready["image"] or inputs["source_fork"] != lock["source"]["commit"]):
            raise ValueError("prefix origin, qualification and locked engine provenance differ")
        origin_receipt = read_json(origin / "result.json")
        rows = read_json(stations)["stations"]["training"]
        station, = [row for row in rows if row["source"] == inputs["station"]]
        if (inputs["condition"] != "B" or inputs["control_hz"] != 30 or inputs["physics_hz"] != 120
                or station["offset"] != inputs["offset"] or origin_receipt["station_offset"] != station["offset"]
                or origin_receipt["split"] != "training" or origin_receipt["embodiment"] != "fixed"
                or origin_receipt["station_id"] != station["source"] or origin_receipt["reset_seed"] != inputs["seed"]
                or origin_receipt["condition"] != inputs["condition"] or origin_receipt["checkpoint"] != inputs["policy_checkpoint"]
                or file_digest(origin / "result.json") != inputs["source_receipt_sha256"]
                or origin_receipt["evidence_sha256"] != inputs["source_artifacts"]
                or any(file_digest(origin / filename) != digest for filename, digest in inputs["source_artifacts"].items())
                or file_digest(evidence / "prefix-reference.npz") != inputs["reference_sha256"]):
            raise ValueError("recorded prefix does not match the qualified fixed training-policy source")

        wire_digests = []
        for stage, status in zip(("prefix", "takeover", "replay"),
                                 ("prefix_reproduced", "strict_takeover", "strict_independent_replay"), strict=True):
            directory = attempt / stage
            receipt = read_json(directory / "result.json")
            if (receipt["stage"] != stage or receipt["status"] != status
                    or any(receipt[k] != inputs[k] for k in ("station", "offset", "seed", "condition", "reference_sha256", "image"))
                    or not read_json(directory / "prefix-comparison.json")["passed"]):
                raise ValueError(f"missing qualified {stage} for this source")
            for filename, key in (("wire.npy", "wire_sha256"), ("phase.npy", "phase_sha256"),
                                  ("physics_120hz.npz", "physics_sha256")):
                if file_digest(directory / filename) != receipt[key]:
                    raise ValueError(f"{stage} qualification file digest differs: {filename}")
            if stage != "prefix":
                validate_physics(receipt["physical_outcome"], inputs["control_hz"])
                if not receipt["physical_outcome"]["strict"] or not receipt["raw_substep_verdict"]["passed"]:
                    raise ValueError(f"{stage} failed strict physical qualification")
                wire_digests.append(receipt["wire_sha256"])
        if wire_digests[0] != wire_digests[1]:
            raise ValueError("qualification replay was given different exported actions")
        with np.load(attempt / "prefix/physics_120hz.npz", allow_pickle=False) as archive:
            native = dict(archive)
        wire = native["wire_action"]
        n = len(wire)
        if n != inputs["entry"]["frame"] + 1 or n * 4 != inputs["entry"]["tick"]:
            raise ValueError("loaded entry and recorded prefix lengths differ")
        with (np.load(evidence / "prefix-reference.npz", allow_pickle=False) as reference,
              np.load(origin / "physical.npz", allow_pickle=False) as source):
            for key, data in (("wire", source["control"][:n, 2:9]), ("state", source["observation_state"][:n]),
                              ("velocity", source["arm_vel_120hz"][:4*n]), ("safety", source["safety_120hz"][:4*n])):
                np.testing.assert_array_equal(reference[key], data)
            np.testing.assert_array_equal(wire, reference["wire"])
            np.testing.assert_array_equal(native["pre_state"], reference["state"])
            safety = reference["safety"]
            source_forces = safety[:, 3:5].astype(np.float32)
            crossed = np.maximum.accumulate(strictly_unlocked(safety[:, 5:8])
                                            | (safety[:, 5] >= np.deg2rad(STRICT_THRESHOLDS["knob_gap_angle_deg"])))
            candidates = ((source_forces[3::4] >= STRICT_THRESHOLDS["finger_force_n"]).all(axis=1)
                          & (safety[3::4, 5] > np.deg2rad(.2)) & (wire[:, 6] == 0) & ~crossed[3::4])
            if np.flatnonzero(candidates).tolist() != [n - 1]:
                raise ValueError("policy prefix does not end at its first eligible loaded intervention")
        np.testing.assert_array_equal(wire, np.load(attempt / "prefix/wire.npy", allow_pickle=False))
        for stage in ("takeover", "replay"):
            path = attempt / stage
            np.testing.assert_array_equal(wire, np.load(path / "wire.npy", allow_pickle=False)[:n])
            phases = np.load(path / "phase.npy", allow_pickle=False)
            changes = np.r_[True, phases[1:] != phases[:-1]]
            if phases[changes].tolist() != list(LOADED_PHASES) or np.count_nonzero(phases == "policy_prefix") != n:
                raise ValueError(f"{stage} does not independently qualify this full policy prefix")
        np.testing.assert_array_equal(native["input_action"], decode(wire))
        return cls(inputs, origin, attempt, native, file_digest(attempt / "replay/result.json"), source_forces, inputs_digest)

    def bind(self, episode):
        output = Path(episode.file.filename).parent
        attrs = episode.create_group("loaded").attrs
        attrs.update(policy_origin=os.path.relpath(self.origin, output),
                     qualified_attempt=os.path.relpath(self.attempt, output),
                     prefix_frames=len(self.native["wire_action"]), checkpoint_id=self.inputs["policy_checkpoint"],
                     source_receipt_sha256=self.inputs["source_receipt_sha256"],
                     source_physical_sha256=self.inputs["source_artifacts"]["physical.npz"],
                     reference_sha256=self.inputs["reference_sha256"], qualification_sha256=self.qualification_digest,
                     inputs_sha256=self.inputs_digest, source_fork=self.inputs["source_fork"],
                     source_commit=self.inputs["source_commit"], source_image=self.inputs["image"],
                     prefix_mode="recorded_policy_wire")

    def confirm(self, trial):
        """Reject a new reset or camera capture that didn't reproduce the loaded policy state."""
        n = len(self.native["wire_action"])
        observed = trial.replay_substeps
        for key in ("tick", "door_joint_pos", "arm_contacts", "camera_clearance"):
            np.testing.assert_array_equal(np.asarray(observed[key]), self.native[key], err_msg=key)
        np.testing.assert_array_equal(np.concatenate(trial.velocities), self.native["arm_velocity"])
        np.testing.assert_array_equal(trial.episode["obs_pre/state"][:n], self.native["pre_state"])
        np.testing.assert_array_equal(trial.input, self.native["input_action"])
        actual = np.asarray(observed["finger_contacts"])
        expected = self.native["finger_contacts"]
        np.testing.assert_array_equal(actual[:, :, 1], expected[:, :, 1])
        a, b = [np.linalg.norm(t[:, :, 0], axis=-1) for t in (actual, expected)]
        threshold = STRICT_THRESHOLDS["finger_force_n"]
        origin = self.source_forces
        # Qualification observed variation only on the right knob finger. The left finger
        # and both panel vectors must reproduce without even a one-ULP allowance.
        np.testing.assert_array_equal(actual[:, 0, 0], expected[:, 0, 0])
        np.testing.assert_array_equal(a[:, 0], origin[:, 0])
        if (not np.array_equal(a >= threshold, origin >= threshold)
                or not same_finger_forces(a, origin, loaded=(a >= threshold) & (origin >= threshold),
                                          max_newtons=7.62939453125e-6)):
            raise EpisodeRejected("loaded prefix differs from the original dual-camera policy contacts")
        loaded = (a >= threshold) & (b >= threshold)
        if (not np.array_equal(a >= threshold, b >= threshold)
                or not same_finger_forces(a, b, loaded=loaded, max_newtons=7.62939453125e-6)
                or not same_finger_forces(actual[:, :, 0], expected[:, :, 0], loaded=loaded[:, :, None],
                                          max_newtons=3.814697265625e-6)):
            raise EpisodeRejected("loaded-prefix contact departed from qualified native precision")
        trial.events["qualified_prefix_frames"] = n


class LoadedTrial(Trial):
    """Execute and preserve the exact float32 wire supplied to the independent replay."""

    def send(self, wire, phase):
        native = decode(wire[None])[0]
        self.last_wire = wire
        if not self.replay:
            append(self.episode["loaded"], "wire_action", wire)
        super().step(native, None if phase == "policy_prefix" else native, phase)
        if self.first_failure is not None:
            raise EpisodeRejected(f"loaded intervention violated strict physics: {self.first_failure}")
        if phase != "policy_prefix":
            if wire[6] != 0 or np.any(self.frame_finger_forces < STRICT_THRESHOLDS["finger_force_n"]):
                raise EpisodeRejected("loaded intervention lost bilateral contact or closed command")
            if phase == "loaded_unlock" and self.strict.gap_tick[0] >= 0:
                raise EpisodeRejected("opening gap reached during loaded unlock")

    def step(self, executed, expert, phase):
        self.send(encode(executed[None])[0], phase)

    def result(self, needs_recovery):
        row = super().result(False)
        phase_names = [p["name"] for p in self.phases]
        accepted = False
        if phase_names == list(LOADED_PHASES):
            entry, pull, hold = [p["start_frame"] for p in self.phases[1:]]
            accepted = bool(row["strict"] and 0 <= self.strict.knob_grasp[0] < entry <= self.strict.unlock[0]
                            < pull <= self.strict.gap[0] < hold and self.strict.loss_tick[0] < 0)
        return dict(row, passed=accepted, recovery_passed=accepted, recovery_requested=True)


def run_loaded_takeover(teacher, prefix):
    trial = teacher.record
    for wire in prefix.native["wire_action"]:
        trial.send(wire, "policy_prefix")
    prefix.confirm(trial)
    continue_loaded(teacher, stable=False)


def continue_loaded(teacher, *, stable):
    """Turn from the last physically issued pose without releasing the existing preload."""
    trial = teacher.record
    target_reached = unlock_margin if stable else strictly_unlocked
    if (trial.strict.knob_grasp[0] < 0 or (not stable and trial.strict.unlock[0] >= 0) or trial.strict.gap_tick[0] >= 0
            or np.min(trial.knob_contact_n) < STRICT_THRESHOLDS["finger_force_n"] or trial.last_wire[6] != 0):
        raise EpisodeRejected("takeover requires loaded closed fingers before unlock and gap")
    baseline = trial.command_pose()
    command = baseline.copy()
    start_angle = float(np.rad2deg(trial.door[1]))
    applied = 0.
    settled = False
    for limit in (45., 47., 49., 51.):
        while applied < limit - start_angle - 1e-6 and not settled:
            handle = float(np.rad2deg(trial.door[1]))
            extra = min(2., max(.25, 45. - handle), limit - start_angle - applied)
            target = baseline.copy()
            target[:3, :3] = baseline[:3, :3] @ Rotation.from_euler("x", -(applied + extra), degrees=True).as_matrix()
            for pose in interpolate(command, target, max(1, round(.8 * teacher.hz * extra / 2))):
                action = pose_action(pose, 0.)
                trial.step(action, action, "loaded_unlock")
                if target_reached(trial.door):
                    settled = not stable or teacher.settled_unlock(trial.command_pose(), "loaded_unlock")
                    if settled:
                        break
            command = trial.command_pose()
            applied += extra
    if not settled or trial.strict.unlock[0] < 0 or trial.strict.gap_tick[0] >= 0:
        raise EpisodeRejected("loaded feedback exhausted twist budget before strict unlock")
    teacher.pull_and_hold(command, pull_phase="loaded_pull", hold_phase="loaded_hold", use_sent_pose=True)
