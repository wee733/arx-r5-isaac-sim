import json

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from door_sim.env.contract import matrices
from door_sim.eval.score import FIELDS


def write_json(path, record):
    temporary = path.with_suffix(".writing")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class Episode:
    """One row contains the observation before the command and the following physical substeps."""
    def __init__(self, file, mount_door, seed, station):
        self.file = file
        self.file.attrs.update(reset_seed=seed, station=station, fps=30)
        self.file["door_in_mount_at_reset"] = mount_door
        self.frames = 0

    def append(self, obs, joint, ik, physical, phase):
        eef = np.r_[ik[:3], Rotation.from_quat(ik[3:7]).as_rotvec(), ik[7]].astype(np.float32)
        values = {**{"obs/" + k: v for k, v in obs.items()}, "action_joint": joint, "action_eef": eef,
                  "ik_abs": ik, "phase": np.bytes_(phase.ljust(12))}
        for name, value in values.items():
            if self.frames == 0:
                shape = value.shape
                self.file.create_dataset(name, shape=(0, *shape), maxshape=(None, *shape), dtype=value.dtype,
                                         chunks=(1, *shape), compression="lzf" if name.endswith("rgb") else None)
            target = self.file[name]
            target.resize(self.frames + 1, axis=0)
            target[self.frames] = value
        if self.frames == 0:
            trace = self.file.create_dataset("physical", shape=(0, len(FIELDS)), maxshape=(None, len(FIELDS)), dtype="f4")
            trace.attrs["columns"] = FIELDS
        trace = self.file["physical"]
        n = len(trace)
        trace.resize(n + len(physical), axis=0)
        trace[n:] = physical
        self.frames += 1


def annotation(paths, output):
    with h5py.File(output, "x") as annotated:
        annotated.attrs["format_version"] = 1
        data = annotated.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": "DoorSim", "type": 2})
        for i, path in enumerate(paths):
            with h5py.File(path) as f:
                if not f.attrs["success"]:
                    raise ValueError(f"unsuccessful SkillGen source {path}")
                demo = data.create_group(f"demo_{i}")
                actions = f["ik_abs"][:]
                demo["actions"] = actions
                demo.attrs["num_samples"] = len(actions)
                info = demo.create_group("obs/datagen_info")
                eef = f["obs/eef_meas"][:]
                info["eef_pose/link6"] = matrices(eef[:, :3], Rotation.from_rotvec(eef[:, 3:6])).astype("f4")
                info["target_eef_pose/link6"] = matrices(actions[:, :3], Rotation.from_quat(actions[:, 3:7])).astype("f4")
                info["object_pose/door"] = np.repeat(f["door_in_mount_at_reset"][()][None], len(actions), axis=0).astype("f4")
                info["subtask_start_signals/knob_interaction"] = (f["phase"][:].astype("U") != "transit".ljust(12))[:, None]
                info.create_group("subtask_term_signals")
