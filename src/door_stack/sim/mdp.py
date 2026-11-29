# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""MDP terms of the ARX door environment (door_stack.sim.env_door)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.envs.mdp import last_action
from isaaclab.managers import ActionTermCfg, SceneEntityCfg
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass

from .asset_queries import arm_state_names, door_state_names, joint_indices
from .lab_tensors import (
    as_torch,
    contact_force_matrix,
    net_contact_forces,
    set_joint_position_target,
)
from door_stack.contracts.behavior import KNOB_HOLD_OPEN, normalize_behavior_family


class MirroredGripperAction(ActionTerm):
    """Preserve a 7-D external action while driving both physical fingers."""

    cfg: MirroredGripperActionCfg

    def __init__(self, cfg: MirroredGripperActionCfg, env) -> None:
        super().__init__(cfg, env)
        self._joint_ids = joint_indices(self._asset, cfg.joint_names)
        self._raw_actions = torch.zeros(
            self.num_envs,
            1,
            device=self.device,
        )
        self._processed_actions = torch.zeros_like(self._raw_actions)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != self._raw_actions.shape:
            raise ValueError(
                f'gripper action must have shape {self._raw_actions.shape}'
            )
        self._raw_actions[:] = actions
        self._processed_actions[:] = torch.clamp(actions, 0.0, 0.044)

    def apply_actions(self) -> None:
        targets = self._processed_actions.expand(-1, 2)
        set_joint_position_target(
            self._asset, targets,
            joint_ids=self._joint_ids,
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        selected = slice(None) if env_ids is None else env_ids
        self._raw_actions[selected] = 0.0
        self._processed_actions[selected] = 0.0


@configclass
class MirroredGripperActionCfg(ActionTermCfg):
    """One action value mapped to both physical finger joints."""

    class_type: type[ActionTerm] = MirroredGripperAction
    joint_names: tuple[str, str] = MISSING


def robot_state(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg('robot'),
) -> torch.Tensor:
    """Return six arm joints plus the active finger coordinate."""
    robot = env.scene[asset_cfg.name]
    ids = joint_indices(robot, arm_state_names(env.cfg.asset_bindings))
    return as_torch(robot.data.joint_pos)[:, ids]


def robot_velocity(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg('robot'),
) -> torch.Tensor:
    """Return velocity in the same seven-dimensional order as state."""
    robot = env.scene[asset_cfg.name]
    ids = joint_indices(robot, arm_state_names(env.cfg.asset_bindings))
    return as_torch(robot.data.joint_vel)[:, ids]


def door_joint_state(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg('door'),
) -> torch.Tensor:
    """Return hinge, handle, and latch coordinates for diagnostics."""
    door = env.scene[asset_cfg.name]
    ids = joint_indices(door, door_state_names(env.cfg.asset_bindings))
    return as_torch(door.data.joint_pos)[:, ids]


def finger_contacts(env) -> torch.Tensor:
    """Return (env, finger, object, xyz) forces; object order is knob/panel."""
    return torch.stack([
        contact_force_matrix(env.scene.sensors[name].data)[:, 0, [1, 0]]
        for name in ('left_panel_contact', 'right_panel_contact')
    ], dim=1)


def arm_contact_forces(env) -> torch.Tensor:
    """Return actual non-finger contact forces for trajectory auditing."""
    return net_contact_forces(env.scene.sensors['arm_contacts'].data)


def _body_pose(asset, body_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    ids, names = asset.find_bodies([body_name], preserve_order=True)
    if names != [body_name]:
        raise ValueError(f'body {body_name!r} is missing from {asset.cfg.prim_path}')
    state = as_torch(asset.data.body_link_state_w)[:, ids[0]]
    return state[:, :3], state[:, 3:7]


def _eef_in_base(env, asset_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
    robot = env.scene[asset_cfg.name]
    bodies = env.cfg.asset_bindings[asset_cfg.name]["bodies"]
    mount = _body_pose(robot, bodies["arm_mount"])
    tool = _body_pose(robot, bodies["end_effector"])
    return math_utils.subtract_frame_transforms(*mount, *tool)


def eef_pos_base(env, asset_cfg: SceneEntityCfg = SceneEntityCfg('robot')) -> torch.Tensor:
    """End effector position in the arm installation frame."""
    return _eef_in_base(env, asset_cfg)[0]


def eef_quat_base(env, asset_cfg: SceneEntityCfg = SceneEntityCfg('robot')) -> torch.Tensor:
    """End effector XYZW orientation in the arm installation frame."""
    return _eef_in_base(env, asset_cfg)[1]


def door_gap_reached(env, angle_deg: float = 10.0) -> torch.Tensor:
    """Signal completion of the knob/gap interaction macro skill."""
    return door_joint_state(env)[:, 0:1] >= torch.deg2rad(
        torch.tensor(angle_deg, device=env.device)
    )


def door_opened(env, angle_deg: float = 29.0) -> torch.Tensor:
    """Signal that the requested physical opening was achieved."""
    return door_joint_state(env)[:, 0:1] >= torch.deg2rad(
        torch.tensor(angle_deg, device=env.device)
    )


def knob_macro_completed(env) -> torch.Tensor:
    """A held-knob macro ends at full opening; legacy knob macros end at gap."""
    family = normalize_behavior_family(env.cfg.behavior_family)
    return door_opened(env) if family == KNOB_HOLD_OPEN else door_gap_reached(env)
