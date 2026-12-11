from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

OPEN = 0.028


def urdf_joint_specs(urdf_path, joint_names):
    urdf = ElementTree.parse(urdf_path).getroot()
    xyz, rpy, axes, limits = [], [], [], []
    for name in joint_names:
        joint = urdf.find(f"./joint[@name='{name}']")
        origin, limit = joint.find("origin"), joint.find("limit")
        xyz.append(np.fromstring(origin.attrib["xyz"], sep=" "))
        rpy.append(np.fromstring(origin.attrib["rpy"], sep=" "))
        axes.append(np.fromstring(joint.find("axis").attrib["xyz"], sep=" "))
        limits.append([float(limit.attrib[key]) for key in ("lower", "upper", "velocity")])
    return (np.asarray(xyz, dtype=np.float64), np.asarray(rpy, dtype=np.float64),
            np.asarray(axes, dtype=np.float64), np.asarray(limits, dtype=np.float64))


def urdf_joint_limits(robot_spec):
    urdf_path = robot_spec["directory"] / robot_spec["semantics"]["planning_files"]["urdf"]
    names = [path.rsplit("/", 1)[-1] for path in
             (*robot_spec["semantics"]["joints"]["arm"], robot_spec["semantics"]["joints"]["fingers"][0])]
    return urdf_joint_specs(urdf_path, names)[3][:, :2].astype(np.float32)


def clamp_joint_target(q_meas, target, limits, max_lead):
    bounded = np.clip(target, limits[:, 0], limits[:, 1])
    arm = np.clip(q_meas[:, :6] + np.clip(bounded[:, :6] - q_meas[:, :6], -max_lead, max_lead),
                  limits[:6, 0], limits[:6, 1])
    return np.column_stack((arm, bounded[:, 6])).astype(np.float32)


def ik_joint_target(q_meas, previous, ik_target, alpha, max_lead):
    smoothed = previous + alpha * (ik_target - previous)
    return q_meas + np.clip(smoothed - q_meas, -max_lead, max_lead)


def state(q_meas, previous_joint, eef_meas):
    return np.concatenate((q_meas, previous_joint - q_meas, eef_meas), axis=-1).astype(np.float32)


def matrices(xyz, rotation):
    result = np.broadcast_to(np.eye(4), (*xyz.shape[:-1], 4, 4)).copy()
    result[..., :3, :3] = rotation.as_matrix()
    result[..., :3, 3] = xyz
    return result


def pose_vector(poses):
    return np.column_stack((poses[:, :3, 3], Rotation.from_matrix(poses[:, :3, :3]).as_rotvec())).astype(np.float32)


def ik_action(pose, grip):
    return np.r_[pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat(), grip].astype(np.float32)


def finite(value, name):
    if not np.isfinite(value).all():
        raise FloatingPointError(f"nonfinite {name}")
    return value
