"""Floating B2 + ARX variant. Leg hold is independent of the eight-dimensional arm action."""

from __future__ import annotations
import math
import torch
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import ContactSensorCfg, CameraCfg
from isaaclab.sim import ArticulationRootPropertiesCfg
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.utils import math as mu
from . import env_door as door
from .asset_loader import sensor_group_path
from .lab_tensors import as_torch

STAND = [v for side in (1, -1, 1, -1) for v in (0.15 * side, 0.67, -1.32)]


class MountFrameIK(DifferentialInverseKinematicsAction):
    """IK and AutoData pose frame is the measured R5a installation link."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.mount_id = self._asset.find_bodies(env.cfg.asset_bindings['robot']['bodies']['arm_mount'])[0][0]

    def _compute_frame_pose(self):
        s = as_torch(self._asset.data.body_link_state_w)
        return mu.subtract_frame_transforms(
            s[:, self.mount_id, :3],
            s[:, self.mount_id, 3:7],
            s[:, self._body_idx, :3],
            s[:, self._body_idx, 3:7],
        )

    @property
    def jacobian_b(self):
        j = self.jacobian_w.clone()
        q = as_torch(self._asset.data.body_link_state_w)[:, self.mount_id, 3:7]
        rot = mu.matrix_from_quat(mu.quat_inv(q))
        j[:, :3, :] = torch.bmm(rot, j[:, :3, :])
        j[:, 3:, :] = torch.bmm(rot, j[:, 3:, :])
        return j


def build(
    manifest,
    *,
    pose=None,
    action="ik_abs",
    name="B2Arx-Door-Expert-v0",
    num_envs=1,
    layout=None,
    policy_hz=30,
):
    env_id, cfg, kwargs = door.build(
        manifest,
        num_envs,
        action=action,
        physics="source_cpu",
        name=name,
        ego_camera={},
        policy_hz=policy_hz,
    )
    if layout is not None:
        from isaaclab.managers import EventTermCfg
        from .scenes.venue_3dgs import attach_shared_venue

        cfg.events.shared_venue = EventTermCfg(
            func=attach_shared_venue, mode="prestartup", params={"layout": layout}
        )
    r = cfg.scene.robot
    robot = cfg.asset_bindings["robot"]
    arm, fingers, legs = (robot["joints"][k] for k in ("arm", "fingers", "legs"))
    robot_path = robot["instance_path"]
    contact = robot["semantics"]["contact_groups"]
    drives = robot["tunables"]["drive_defaults"]
    arm_gains, leg_gains, finger_gains = (drives[name] for name in ("arm", "legs", "fingers"))
    if pose is not None:
        r.init_state.pos = tuple(pose[:3])
        yaw = pose[3]
        r.init_state.rot = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    r.init_state.joint_pos = {
        **r.init_state.joint_pos,
        **dict(zip(legs, STAND, strict=True)),
    }
    r.spawn.articulation_props = ArticulationRootPropertiesCfg(
        fix_root_link=False,
        enabled_self_collisions=True,
        solver_position_iteration_count=32,
        solver_velocity_iteration_count=4,
    )
    r.actuators = {
        "legs": ImplicitActuatorCfg(
            joint_names_expr=legs,
            stiffness=leg_gains["stiffness_Nm_per_rad"],
            damping=leg_gains["damping_Nm_s_per_rad"],
            effort_limit_sim=dict(zip(legs, [200.0, 200.0, 320.0] * 4, strict=True)),
        ),
        "arm": ImplicitActuatorCfg(
            joint_names_expr=arm, stiffness=arm_gains["stiffness_Nm_per_rad"],
            damping=arm_gains["damping_Nm_s_per_rad"], effort_limit_sim=100.0
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=fingers,
            stiffness=finger_gains["stiffness_N_per_m"],
            damping=finger_gains["damping_N_s_per_m"],
            effort_limit_sim=60.0,
        ),
    }
    if action == "ik_abs":
        cfg.actions.arm_action.class_type = MountFrameIK
    cfg.scene.feet_contact = ContactSensorCfg(prim_path=sensor_group_path(robot, "feet"), history_length=1)
    ground = cfg.arx_asset_manifest["assets"]["ground"]
    ground_collider = ground["instance_path"] + "/" + ground["collision_prim"]
    for leg, foot in zip(("FL", "FR", "RL", "RR"), contact["feet"], strict=True):
        setattr(cfg.scene, "foot_ground_" + leg, ContactSensorCfg(
            prim_path=robot_path + "/" + foot, history_length=1, filter_prim_paths_expr=[ground_collider]))
    left, right = contact["grasp_bodies"]
    cfg.scene.finger_self_contact = ContactSensorCfg(
        prim_path=robot_path + "/" + left, history_length=1, filter_prim_paths_expr=[robot_path + "/" + right])
    cfg.scene.body_contact = ContactSensorCfg(prim_path=sensor_group_path(robot, "chassis_bodies"), history_length=1)
    cfg.scene.leg_contact = ContactSensorCfg(prim_path=sensor_group_path(robot, "leg_bodies"), history_length=1)
    if cfg.scene.overview_camera is not None:
        import numpy as np
        from scipy.spatial.transform import Rotation

        position = np.array([2.6, -3.6, 2.1])
        lookat = np.array([0.0, -0.8, 0.65])
        z = (position - lookat) / np.linalg.norm(position - lookat)
        x = np.cross([0.0, 0.0, 1.0], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        cfg.scene.overview_camera.offset = CameraCfg.OffsetCfg(
            pos=tuple(position),
            rot=tuple(Rotation.from_matrix(np.stack([x, y, z], axis=1)).as_quat()),
            convention="opengl",
        )
        cfg.scene.overview_camera.spawn.focal_length = 24.0
        cfg.scene.overview_camera.spawn.clipping_range = (0.02, 20.0)
    cfg.terminations.success = None
    cfg.recorders = None
    cfg.b2arx_control = dict(
        leg_kp=r.actuators["legs"].stiffness,
        leg_kd=r.actuators["legs"].damping,
        leg_target=STAND,
        arm_kp=r.actuators["arm"].stiffness,
        arm_kd=r.actuators["arm"].damping,
        gripper_kp=r.actuators["gripper"].stiffness,
        gripper_kd=r.actuators["gripper"].damping,
        pose_frame=robot["bodies"]["arm_mount"],
        floating=True,
        self_collision=True,
    )
    return env_id, cfg, kwargs
