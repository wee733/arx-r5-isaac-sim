"""Lossless pose-action encoding for the official GR00T XYZ_ROTVEC interface."""

import numpy as np
from scipy.spatial.transform import Rotation

POSE_NAMES = ["x_m", "y_m", "z_m", "rx_rad", "ry_rad", "rz_rad", "finger_m"]


def policy_state(tool_in_mount, joints):
    rotation = Rotation.from_matrix(tool_in_mount[:3, :3]).as_rotvec()
    return np.r_[tool_in_mount[:3, 3], rotation, joints[6], joints[:6]].astype(np.float32)


def encode(actions):
    actions = np.asarray(actions)
    if actions.ndim != 2 or actions.shape[1] != 8:
        raise ValueError("expected [xyz, quaternion_xyzw, finger_m]")
    if not np.isfinite(actions).all() or not np.allclose(
        np.linalg.norm(actions[:, 3:7], axis=1), 1, atol=1e-4, rtol=0
    ):
        raise ValueError("action must contain a finite unit XYZW quaternion")
    return np.concatenate(
        (actions[:, :3], Rotation.from_quat(actions[:, 3:7]).as_rotvec(), actions[:, 7:8]), axis=1
    ).astype(np.float32)


def decode(actions):
    actions = np.asarray(actions)
    if actions.ndim != 2 or actions.shape[1] != 7:
        raise ValueError("expected [xyz, rotation_vector, finger_m]")
    if not np.isfinite(actions).all():
        raise ValueError("nonfinite exported action")
    return np.concatenate(
        (actions[:, :3], Rotation.from_rotvec(actions[:, 3:6]).as_quat(), actions[:, 6:7]), axis=1
    ).astype(np.float32)
