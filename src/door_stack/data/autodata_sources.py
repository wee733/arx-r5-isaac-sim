"""Admit independently replayed fixed-arm sources and annotate their measured pregrasp for AutoData."""
import json
from pathlib import Path

import h5py
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from door_stack.contracts.pose_codec import decode, encode
from door_stack.data.auditor import columns, require_substeps, verify_injected_grasp, verify_recovery_alignment
from door_stack.data.fingerprint import file_digest


def _probe_replay(directory, controller, recovery):
    replay = json.loads((directory / "replay.json").read_text())
    recording = directory / "episode.h5"
    if (not replay["strict"] or not replay["passed"] or replay["action_source"] != "decoded_export"
            or replay["source_hdf5_sha256"] != file_digest(recording)
            or bool(replay["recovery_passed"]) != recovery
            or not np.isfinite(replay["hold_s"]) or replay["hold_s"] < 1.0):
        raise ValueError(f"Missing strictly replayed controller evidence in {directory}")
    with h5py.File(recording) as f, np.load(directory / "replay.npz") as trace:
        ep = f["episode"]
        if ep.attrs["condition"] != controller or not ep.attrs["strict"] or replay["frames"] != len(ep["phase_id"]):
            raise ValueError("Replay condition or frame count disagrees with the recording")
        wire = directory / "wire_actions.npy"
        if file_digest(wire) != replay["exported_action_sha256"]:
            raise ValueError("Independent replay refers to a different exported action file")
        exported = np.load(wire, allow_pickle=False)
        if exported.dtype != np.float32:
            raise ValueError("Expected float32 model-facing actions")
        np.testing.assert_array_equal(exported, encode(ep["executed_action"][:]))
        np.testing.assert_allclose(trace["input_action"], decode(exported), atol=1e-6, rtol=0)
        speeds, door = trace["arm_velocity"], trace["door_joint_pos"]
        fps = int(ep.attrs["fps"])
        if fps not in (15, 30):
            raise ValueError("Invalid policy rate in independent physics trace")
        rows = (replay["frames"], 120 // fps)
        if (speeds.shape != (*rows, 6) or door.shape != (*rows, 3)
                or not np.isfinite(speeds).all() or not np.isfinite(door).all()
                or np.max(np.abs(speeds)) > 1.0 or door[-1, -1, 0] <= np.deg2rad(29)):
            raise ValueError("Independent physics trace failed the speed or opening threshold")
        names = json.loads(ep.attrs["phase_names"])
        phases = ep["phase_id"][:]
        distance = verify_injected_grasp(ep, names, phases)
        if bool(distance) != recovery:
            raise ValueError("replay qualification differs from the registered grasp displacement")
        if recovery:
            original = json.loads((directory / "result.json").read_text())
            events = original["events"]
            labels = ep["recovery_label_valid"][:]
            if labels.dtype != bool or not np.array_equal(labels, phases == names.index("recover_alignment")):
                raise ValueError("recovery qualification has mismatched phase and labels")
            verify_recovery_alignment(ep, labels, original, replay)
            offset, settled = events["offset_error_m"], events["recovered_error_m"]
            if not (np.isfinite([offset, settled]).all() and offset >= .012 and 0 <= settled < .004):
                raise ValueError("Recovery evidence lacks a measured misgrasp and subsequent realignment")
        require_substeps(directory, replay, fps)


def annotate_source(source: Path, gate_path: Path, stations: Path, output: Path | None, configs: Path):
    """Materialize only fixed-size numeric datagen inputs. Preserve the source recording by digest."""
    gate = json.loads(gate_path.read_text())
    digest = file_digest(source)
    if (gate["source_hdf5_sha256"] != digest or not gate["normal_replay_passed"]
            or not gate["recovery_replay_passed"]):
        raise ValueError("Controller gate does not admit this source recording")
    for name, recovery in (("normal_replay", False), ("recovery_replay", True)):
        _probe_replay((gate_path.parent / gate[name]).resolve().parent, gate["controller"], recovery)
    frozen = json.loads(stations.read_text())
    with h5py.File(source) as f, np.load(source.with_name("replay.npz")) as trace:
        ep = f["episode"]
        if (ep.attrs["split"] != "training" or ep.attrs["diagnostic_only"]
                or ep.attrs["condition"] != gate["controller"] or ep.attrs["object_ref"] != "door"):
            raise ValueError("Augmentation requires a training source captured under the qualified controller")
        admitted_replays = {(gate_path.parent / gate[k]).resolve() for k in ("normal_replay", "recovery_replay")}
        if source.with_name("replay.json").resolve() not in admitted_replays:
            _probe_replay(source.parent, gate["controller"], bool(ep.attrs["disturbance_m"]))
        replay = json.loads(source.with_name("replay.json").read_text())
        state, _, _, audit = columns(ep, frozen, replay, trace)
        if not replay["strict"]:
            raise ValueError("Source failed independent strict replay")
        names = json.loads(ep.attrs["phase_names"])
        phases = ep["phase_id"][:]
        start, = np.flatnonzero(np.diff((phases != names.index("transit_pregrasp")).astype(int)) == 1)
        if phases[start+1] != names.index("approach_knob"):
            raise ValueError("Missing transit-to-contact handoff")
        actions = ep["executed_action"][:]
        obj = ep["obs_pre/object_pose_mount"][:]
        if obj.shape != (len(state),4,4) or not np.isfinite(obj).all():
            raise ValueError("Missing measured door-root transforms in the arm mount frame")
        def matrices(pos, rot):
            result = np.tile(np.eye(4, dtype=np.float32), (len(pos), 1, 1))
            result[:, :3, :3] = rot.as_matrix()
            result[:, :3, 3] = pos
            return result
        task = yaml.safe_load((configs / "tasks/arx_door_knob_hold_open.yaml").read_text())
        (eef,) = task["subtasks"]
        audit.update(source_hdf5_sha256=digest, controller=gate["controller"], pregrasp_frame=int(start+1))
        if output is None:
            return audit
        with h5py.File(output, "x") as exported:
            exported.attrs["format_version"] = 1
            demos = exported.create_group("data")
            demos.attrs["env_args"] = json.dumps({"env_name": ep.attrs["env_name"], "type": 2})
            demos.attrs["total"] = len(state)
            demo = demos.create_group("demo_0")
            demo.attrs.update(num_samples=len(state), success=True, seed=ep.attrs["reset_seed"],
                              source_id=ep.attrs["source_id"], split="training", source_hdf5_sha256=digest)
            demo["actions"] = actions
            info = demo.create_group("obs/datagen_info")
            info[f"eef_pose/{eef}"] = matrices(state[:,:3], Rotation.from_rotvec(state[:,3:6]))
            info[f"target_eef_pose/{eef}"] = matrices(actions[:,:3], Rotation.from_quat(actions[:,3:7]))
            info["object_pose/door"] = obj.astype("float32")
            info["subtask_start_signals/knob_interaction"] = (np.arange(len(state)) > start)[:,None]
            info.create_group("subtask_term_signals")
        return audit
