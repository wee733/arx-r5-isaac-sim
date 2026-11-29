"""Reversible ACT labels anchored to the observed arm pose at each replan."""

import numpy as np
from scipy.spatial.transform import Rotation

REPRESENTATION = "delta_mount_xyz_tool_local_so3_absolute_gripper"


def relative_chunks(state, absolute, horizon):
    start = np.arange(len(absolute))[:, None]
    time = start + np.arange(horizon)
    mask = time >= len(absolute)
    targets = absolute[np.minimum(time, len(absolute) - 1)]
    result = targets.copy()
    result[..., :3] -= state[:, None, :3]
    initial_rot = Rotation.from_rotvec(np.repeat(state[:, 3:6], horizon, axis=0))
    target_rot = Rotation.from_rotvec(targets[..., 3:6].reshape(-1, 3))
    result[..., 3:6] = (
        (initial_rot.inv() * target_rot).as_rotvec().reshape(len(absolute), horizon, 3)
    )
    return result, mask


def absolute_chunk(state, relative):
    result = np.asarray(relative, dtype=np.float32).copy()
    result[:, :3] += state[:3]
    result[:, 3:6] = (
        Rotation.from_rotvec(state[3:6]) * Rotation.from_rotvec(relative[:, 3:6])
    ).as_rotvec()
    return result
