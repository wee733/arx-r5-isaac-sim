"""Privileged direct task using the frozen workcell and measured PhysX substeps."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
import warp as wp

from autodata_utils.tensor_utils import as_torch
from door_sim.assets.workcell import load_workcell
from door_sim.env.contract import OPEN, urdf_joint_limits, urdf_joint_specs
from door_sim.env.physical import GRASP_AXES, TCP_LENGTH, DoorSensors
from door_sim.env.scene import physical_scene_class, physx_cfg
from door_sim.eval.score import (
    GRASP_DISTANCE, GRASP_FORCE, HOLD_TICKS, MAX_CONTACT_FORCE_N, OPEN_DEG, SPEED_LIMIT,
    UNLOCK_DEG, UNLOCK_LATCH_M,
)
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import math as lm

from .dr import FRICTION_BUCKETS, HANDLE_D, HANDLE_K, HINGE_D, JOINT_JITTER, NOMINAL, PANEL_MASS, PHYSICS_RANGES, STATION_LIMIT

ACTION_DIM = 7
SUBSTEPS, EPISODE_STEPS = 4, 360
MAX_LEAD = 0.10
DISCOUNT = 0.995
CLEAR_DEG = 3.
PULL_ROLL_RAD = np.deg2rad(-48.)
HOME_MIX = (1., 0., 0., 0., 0.)
METRICS = ("episodes", "successes", "overspeed", "reached", "grasped", "unlocked", "peak_force_sum", "starts")
OBS_GROUPS = dict(state=20, dq=6, knob_pos_mount=3, knob_rel_tcp=3, stage_target_rotvec_err=3,
                  door_state=3, contacts=3, dr_params=6, open_tangent=3, hinge_vel=1, phase_flags=3)
OBS_DIM = sum(OBS_GROUPS.values())
OBS_SLICES = {}
offset = 0
for group, width in OBS_GROUPS.items():
    OBS_SLICES[group] = slice(offset, offset + width)
    offset += width


def opening_tangent(axis_open, radial):
    tangent = torch.linalg.cross(axis_open, radial)
    return tangent / tangent.norm(dim=1, keepdim=True)


def privileged(state, dq, tool_xyz, tool_quat, knob, grasp_quat, door, forces, dr, tangent, hinge_vel, flags, grasp_seen):
    axis = torch.zeros_like(tool_xyz)
    axis[:, 0] = TCP_LENGTH
    rel = knob - (tool_xyz + lm.quat_apply(tool_quat, axis))
    roll = grasp_seen.to(state.dtype) * PULL_ROLL_RAD
    target = lm.quat_mul(grasp_quat, lm.quat_from_angle_axis(roll, axis / TCP_LENGTH))
    error = lm.axis_angle_from_quat(lm.quat_mul(lm.quat_conjugate(tool_quat), target))
    obs = torch.cat((state, dq, knob, rel, error, door, forces.log1p(), dr, tangent, hinge_vel, flags), dim=-1)
    torch._assert_async(torch.isfinite(obs).all(), "nonfinite privileged observation")
    return obs


def joint_target(q, last_grip, action, max_lead: float, open_width: float):
    grip = torch.where(action[:, 6] > .5, open_width, torch.where(action[:, 6] < -.05, 0., last_grip))
    arm = q + action[:, :6].clamp(-1., 1.) * max_lead
    return torch.cat((arm, grip[:, None]), dim=1)


def rotvec_quat(vector: torch.Tensor) -> torch.Tensor:
    angle = vector.norm(p=2, dim=1, keepdim=True)
    return torch.cat((.5 * torch.sinc(angle / (2. * torch.pi)) * vector, (angle / 2.).cos()), dim=1)


class ArmKinematics(torch.nn.Module):
    def __init__(self, robot):
        super().__init__()
        urdf_path = robot["directory"] / robot["semantics"]["planning_files"]["urdf"]
        names = [path.rsplit("/", 1)[-1] for path in robot["semantics"]["joints"]["arm"]]
        origins, rpy, axes, limits = urdf_joint_specs(urdf_path, names)
        self.register_buffer("origins", torch.tensor(origins, dtype=torch.float32))
        self.register_buffer("rotations", lm.quat_from_euler_xyz(*torch.tensor(rpy, dtype=torch.float32).T))
        self.register_buffer("axes", torch.tensor(axes, dtype=torch.float32))
        self.register_buffer("limits", torch.tensor(limits[:, :2], dtype=torch.float32))
        self.register_buffer("regularizer", torch.eye(6) * .035**2)
        self.register_buffer("tool_x", torch.tensor([[1., 0., 0.]]))
        self.tcp_length = TCP_LENGTH

    def forward(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = q.shape[0]
        position = q.new_zeros((n, 3))
        rotation = q.new_zeros((n, 4))
        rotation[:, 3] = 1.
        points, angular = [], []
        for i in range(6):
            position = position + lm.quat_apply(rotation, self.origins[i].expand(n, 3))
            rotation = lm.quat_mul(rotation, self.rotations[i].expand(n, 4))
            axis = self.axes[i].expand(n, 3)
            points.append(position)
            angular.append(lm.quat_apply(rotation, axis))
            rotation = lm.quat_mul(rotation, lm.quat_from_angle_axis(q[:, i], axis))
        tcp = position + self.tcp_length * lm.quat_apply(rotation, self.tool_x.expand(n, 3))
        axes = torch.stack(angular, dim=1)
        linear = torch.linalg.cross(axes, tcp[:, None] - torch.stack(points, dim=1))
        jacobian = torch.cat((linear, .15 * axes), dim=2).transpose(1, 2)
        return tcp, rotation, jacobian

    def solve(self, jac: torch.Tensor, linear: torch.Tensor, angular: torch.Tensor) -> torch.Tensor:
        transpose = jac.transpose(1, 2)
        twist = torch.cat((linear, .15 * angular), dim=1)
        solved = torch.linalg.solve_ex(jac @ transpose + self.regularizer, twist.unsqueeze(2))[0]
        return (transpose @ solved).squeeze(2)


class HybridTeacher(torch.nn.Module):
    """Closed-loop approach and unlock with a caller-owned pull latch."""

    def __init__(self, actor, kinematics):
        super().__init__()
        self.actor = actor
        self.max_lead = MAX_LEAD
        self.open_width = OPEN
        self.kinematics = kinematics
        self.register_buffer("tool_z", torch.tensor([[0., 0., 1.]]))
        self.rel_start = OBS_SLICES["knob_rel_tcp"].start
        self.rot_start = OBS_SLICES["stage_target_rotvec_err"].start
        self.door_start = OBS_SLICES["door_state"].start
        self.contact_start = OBS_SLICES["contacts"].start
        self.dr_start = OBS_SLICES["dr_params"].start
        self.friction_index = OBS_SLICES["dr_params"].stop - 1
        self.handle_dr_half_range = (PHYSICS_RANGES["handle_stiffness_scale"][1] - PHYSICS_RANGES["handle_stiffness_scale"][0]) / 2.
        self.friction_dr_half_range = (PHYSICS_RANGES["friction_scale"][1] - PHYSICS_RANGES["friction_scale"][0]) / 2.
        self.unlock_rad = float(np.deg2rad(UNLOCK_DEG))
        self.unlock_latch = UNLOCK_LATCH_M
        self.clear_rad = float(np.deg2rad(CLEAR_DEG))
        self.pull_roll = float(PULL_ROLL_RAD)
        self.roll_lead = float(np.deg2rad(14.))
        self.roll_step_min = float(np.deg2rad(1.2))
        self.roll_step_max = float(np.deg2rad(3.5))
        self.roll_step_loaded = float(np.deg2rad(2.))
        self.roll_ramp_rad = float(np.deg2rad(12.))

    def _grasp_frame_from_quat(self, obs: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
        # The mount and panel both yaw about +Z. The zero-roll grasp frame therefore has +Z up,
        # even after the observation has switched to the rolled frame and fingertips lose contact.
        stage = lm.quat_mul(quat, rotvec_quat(obs[:, self.rot_start:self.rot_start + 3]))
        x = self.kinematics.tool_x.expand(obs.shape[0], 3)
        z = self.tool_z.expand_as(x)
        derolled = lm.quat_mul(stage, lm.quat_from_angle_axis(x[:, 1] - self.pull_roll, x))
        rolled = lm.quat_apply(derolled, z)[:, 2] > lm.quat_apply(stage, z)[:, 2]
        return torch.where(rolled[:, None], derolled, stage)

    @torch.jit.export
    def grasp_frame(self, obs: torch.Tensor) -> torch.Tensor:
        return self._grasp_frame_from_quat(obs, rotvec_quat(obs[:, 17:20]))

    def forward(self, obs: torch.Tensor, in_contact_skill: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q = obs[:, :6]
        last_grip = obs[:, 6] + obs[:, 13]
        rel = obs[:, self.rel_start:self.rel_start + 3]
        distance = rel.norm(p=2, dim=1)
        hinge, handle, latch = obs[:, self.door_start:self.door_start + 3].unbind(dim=1)
        unlocked = (handle >= self.unlock_rad) & (latch >= self.unlock_latch)

        quat = rotvec_quat(obs[:, 17:20])
        inverse = lm.quat_conjugate(quat)
        grasp = self._grasp_frame_from_quat(obs, quat)
        x = self.kinematics.tool_x.expand_as(rel)
        grasp_x = lm.quat_apply(grasp, x)
        axial = (rel * grasp_x).sum(dim=1)
        lateral_error = rel - axial[:, None] * grasp_x
        lateral = lateral_error.norm(p=2, dim=1)
        tool_from_grasp = lm.axis_angle_from_quat(lm.quat_mul(lm.quat_conjugate(grasp), quat))
        rot_err = tool_from_grasp.norm(p=2, dim=1)
        pregrasp = (lateral > .003) | (rot_err > .12) | (axial < -.01)
        centered = (distance <= .010) & (rot_err <= .15)
        handle_roll = -handle.clamp(min=0., max=-self.pull_roll)
        handle_frame = lm.quat_mul(grasp, lm.quat_from_angle_axis(handle_roll, x))
        handle_err = lm.axis_angle_from_quat(lm.quat_mul(inverse, handle_frame)).norm(p=2, dim=1)
        already_closed = last_grip < .5 * self.open_width
        holding = already_closed & (distance <= .015) & (handle_err <= .25)
        in_contact_skill = (in_contact_skill | unlocked | ((hinge >= self.clear_rad) & holding)) & (distance <= .035)
        limits = self.kinematics.limits
        rl_target = joint_target(q, last_grip, self.actor(obs), self.max_lead, self.open_width)
        # Smooth the pull target through the strike while the latch is still loaded.
        previous_arm = (q + obs[:, 7:13].clamp(-self.max_lead, self.max_lead)).clamp(limits[:, 0], limits[:, 1])
        rl_arm = rl_target[:, :6].clamp(limits[:, 0], limits[:, 1])
        clearance = (hinge / self.clear_rad).clamp(0., 1.)
        pull_blend = .45 + .55 * clearance
        pull_arm = torch.lerp(previous_arm, rl_arm, pull_blend[:, None]).clamp(limits[:, 0], limits[:, 1])
        close = centered | holding
        bilateral = (obs[:, self.contact_start:self.contact_start + 2].expm1() >= 3.).all(dim=1)
        twisting = close & already_closed & bilateral
        # Slow twisting as spring load rises relative to the available friction.
        stiffness = 1. + self.handle_dr_half_range * obs[:, self.dr_start]
        friction = 1. + self.friction_dr_half_range * obs[:, self.friction_index]
        load = ((stiffness / friction - 1.8) / .25).clamp(0., 1.)
        roll_step_max = self.roll_step_max + (self.roll_step_loaded - self.roll_step_max) * load
        ramp = (handle / self.roll_ramp_rad).clamp(0., 1.)
        roll_step = self.roll_step_min + (roll_step_max - self.roll_step_min) * ramp
        twist_roll = torch.maximum(handle_roll - self.roll_lead, tool_from_grasp[:, 0] - roll_step)
        desired_roll = torch.where(twisting, twist_roll.clamp_min(self.pull_roll), handle_roll)
        desired_roll = torch.where(close & already_closed, desired_roll, 0.)
        # Continue applying wrist torque during crossover so the knob does not spring back into the strike.
        crossover_roll = (tool_from_grasp[:, 0] - roll_step).clamp(min=self.pull_roll, max=0.)
        desired_roll = torch.where(in_contact_skill & (hinge < self.clear_rad), crossover_roll, desired_roll)
        desired_quat = lm.quat_mul(grasp, lm.quat_from_angle_axis(desired_roll, x))
        angular = lm.axis_angle_from_quat(lm.quat_mul(desired_quat, inverse))
        axial_error = axial - .06 * (pregrasp & ~close)
        axial_gain = torch.where(pregrasp | close, .45, .18)
        linear_step = axial_gain[:, None] * axial_error[:, None] * grasp_x + 1.15 * lateral_error
        linear_step = linear_step / (1. + linear_step.norm(p=2, dim=1, keepdim=True) / .025)
        _, _, jac = self.kinematics(q)
        delta = self.kinematics.solve(jac, linear_step, .55 * angular)
        delta = delta / (delta.abs().amax(dim=1, keepdim=True) / self.max_lead).clamp_min(1.)
        ik_arm = q + ((q + delta).clamp(limits[:, 0], limits[:, 1]) - q).clamp(-self.max_lead, self.max_lead)
        ik_target = torch.cat((ik_arm, torch.where(close, 0., self.open_width)[:, None]), dim=1)
        pull_wrist = torch.lerp(ik_arm[:, 5], pull_arm[:, 5], clearance).clamp(limits[5, 0], limits[5, 1])
        pull_arm_clamped = q + (torch.cat((pull_arm[:, :5], pull_wrist[:, None]), dim=1) - q).clamp(-self.max_lead, self.max_lead)
        pull_arm_clamped = pull_arm_clamped.clamp(limits[:, 0], limits[:, 1])
        rl_target = torch.cat((pull_arm_clamped, rl_target[:, 6:]), dim=1)
        return torch.where(in_contact_skill[:, None], rl_target, ik_target), in_contact_skill


def normalize_physics(phys, nominal=None, half_range=None):
    if nominal is None:
        nominal = phys.new_tensor(NOMINAL)
    if half_range is None:
        lo, hi = phys.new_tensor(tuple(PHYSICS_RANGES.values())).T
        half_range = (hi - lo) / 2.
    return (phys - nominal) / half_range


def apply_door_physics(door, materials, drive_joints, panel_id, panel_inertia, physics, env_ids,
                       friction_scales, bucket=None):
    p = physics.contiguous()
    if bucket is None:
        matches = p[:, 5:6] == friction_scales
        assert bool(matches.any(1).all()), "invalid friction bucket"
        bucket = matches.int().argmax(1)
    door.write_joint_stiffness_to_sim_index(
        stiffness=torch.stack((p[:, 3], p[:, 0] * HANDLE_K), 1), joint_ids=drive_joints, env_ids=env_ids)
    door.write_joint_damping_to_sim_index(
        damping=torch.stack((p[:, 2] * HINGE_D, p[:, 1] * HANDLE_D), 1), joint_ids=drive_joints, env_ids=env_ids)
    door.set_masses_index(masses=(p[:, 4:5] * PANEL_MASS).contiguous(), body_ids=[panel_id], env_ids=env_ids)
    door.set_inertias_index(inertias=(p[:, 4, None, None] * panel_inertia).contiguous(),
                            body_ids=[panel_id], env_ids=env_ids)
    ids_and_bucket = torch.stack((env_ids.to(torch.int64), bucket.to(torch.int64)), dim=0).cpu()
    cpu_ids = ids_and_bucket[0].to(torch.int32).contiguous()
    cpu_bucket = ids_and_bucket[1]
    for material in materials:
        material.write(cpu_ids, cpu_bucket)


def measure_workcell_frames(arm, door, mount_id, tool_id, panel_id, handle_id, knob_offset, *, need_panel=True):
    arm_pose = as_torch(arm.data.body_link_pose_w)
    mount_xyz, mount_quat = arm_pose[:, mount_id, :3], arm_pose[:, mount_id, 3:]
    tool_xyz, tool_quat = lm.subtract_frame_transforms(mount_xyz, mount_quat,
                                                       arm_pose[:, tool_id, :3], arm_pose[:, tool_id, 3:])
    door_pose = as_torch(door.data.body_link_pose_w)
    handle = door_pose[:, handle_id]
    knob_world = handle[:, :3] + lm.quat_apply(handle[:, 3:], knob_offset)
    knob = lm.quat_apply_inverse(mount_quat, knob_world - mount_xyz)
    if not need_panel:
        return tool_xyz, tool_quat, knob, None
    panel = door_pose[:, panel_id]
    panel_quat = lm.quat_mul(lm.quat_conjugate(mount_quat), panel[:, 3:])
    return tool_xyz, tool_quat, knob, panel_quat


def build_teacher_obs(arm, door, mount_id, tool_id, panel_id, handle_id, arm6_idx, door_idx, hinge_idx,
                      state_prefix, forces, dr, knob_offset, hinge_local, grasp_rotation, axis_open_w,
                      valid_grasp, unlocked, grasp_frame_rolled, clear_rad):
    xyz, quat, knob, panel_quat = measure_workcell_frames(
        arm, door, mount_id, tool_id, panel_id, handle_id, knob_offset, need_panel=True)
    state = torch.cat((state_prefix, xyz, lm.axis_angle_from_quat(quat)), dim=1)
    grasp = lm.quat_mul(panel_quat, grasp_rotation)
    dq = as_torch(arm.data.joint_vel)[:, arm6_idx]
    door_q = as_torch(door.data.joint_pos)[:, door_idx]
    hinge_vel = as_torch(door.data.joint_vel)[:, hinge_idx:hinge_idx + 1]
    panel = as_torch(door.data.body_link_pose_w)[:, panel_id]
    mount = as_torch(arm.data.body_link_pose_w)[:, mount_id]
    center_w = panel[:, :3] + lm.quat_apply(panel[:, 3:], hinge_local)
    radial = knob - lm.quat_apply_inverse(mount[:, 3:], center_w - mount[:, :3])
    tangent = opening_tangent(lm.quat_apply_inverse(mount[:, 3:], axis_open_w), radial)
    flags = torch.stack((valid_grasp, unlocked, door_q[:, 0] >= clear_rad), dim=1)
    obs = privileged(state, dq, xyz, quat, knob, grasp, door_q, forces, dr, tangent, hinge_vel, flags,
                     grasp_frame_rolled)
    return obs, quat, grasp


def update_grasp_unlock(trace, grip_closed, grasp_seen, unlocked):
    centered = trace[:, :, 5] <= GRASP_DISTANCE
    min_bilateral = trace[:, :, 3:5].amin(dim=2)
    valid_grasp = grip_closed & (centered & (min_bilateral >= GRASP_FORCE)).all(dim=1)
    instant_unlock = ((trace[:, :, 1] >= UNLOCK_DEG) & (trace[:, :, 2] >= UNLOCK_LATCH_M)).any(dim=1)
    first_grasp = valid_grasp & ~grasp_seen
    valid_unlock = valid_grasp & instant_unlock
    first_unlock = valid_unlock & ~unlocked
    grasp_seen |= valid_grasp
    unlocked |= valid_unlock
    return valid_grasp, instant_unlock, first_grasp, first_unlock, min_bilateral


def config(spec, count, seed, device):
    Scene, _, _ = physical_scene_class(spec, with_cameras=False)
    return DirectRLEnvCfg(
        scene=Scene(num_envs=count, env_spacing=spec["env_spacing_m"], replicate_physics=device == "cuda:0",
                    filter_collisions=True),
        sim=SimulationCfg(dt=1/120, render_interval=SUBSTEPS, device=device, physics=physx_cfg()),
        decimation=SUBSTEPS, episode_length_s=EPISODE_STEPS / 30, seed=seed,
        observation_space=OBS_DIM, action_space=gym.spaces.Box(-1.0, 1.0, (ACTION_DIM,), np.float32))


class FrictionMaterials:
    """Cache the authored per-shape material rows and scaled PhysX tuples."""

    def __init__(self, asset, bodies):
        view = asset.root_view
        counts = [asset._physics_sim_view.create_rigid_body_view(path).max_shapes for path in view.link_paths[0]]
        boundaries = np.r_[0, np.cumsum(counts)]
        assert boundaries[-1] == view.max_shapes
        self.shapes = [shape for body in asset.map_body_ids_to_backend(bodies)
                       for shape in range(boundaries[body], boundaries[body + 1])]
        self.view = view
        self.materials = as_torch(view.get_material_properties()).clone()
        self.buckets = self.materials[0, self.shapes].expand(len(FRICTION_BUCKETS), -1, -1).clone()
        self.buckets[:, :, :2] *= torch.tensor(FRICTION_BUCKETS)[:, None, None]
        assert torch.equal(self.materials[:, self.shapes], self.materials[0, self.shapes].expand(asset.num_instances, -1, -1))

    def write(self, ids, bucket):
        self.materials[ids[:, None], self.shapes] = self.buckets[bucket]
        self.view.set_material_properties(wp.from_torch(self.materials), wp.from_torch(ids))


class DoorTeacherEnv(DirectRLEnv):
    def __init__(self, count, seed, device, *, randomize, reset_mix=HOME_MIX, rsi_bank=None):
        _, self.spec = load_workcell()
        self.randomize = randomize
        super().__init__(config(self.spec, count, seed, device))
        assert not self._physics_handles_decimation
        self.render_enabled = False
        self.arm, self.door = self.scene["robot"], self.scene["door"]
        self.arm_joints = self.arm.find_joints([f"joint{i}" for i in range(1, 9)], preserve_order=True)[0]
        self.ids = self.arm_joints[:7]
        self.fingers = self.arm_joints[6:]
        self.arm_joints_idx = torch.as_tensor(self.arm_joints, device=device, dtype=torch.long)
        self.ids_idx = torch.as_tensor(self.ids, device=device, dtype=torch.long)
        self.ids6_idx = self.ids_idx[:6]
        self.mount_id, self.tool_id = self.arm.find_bodies(["base_link", "link6"], preserve_order=True)[0]
        geometry = DoorSensors(SimpleNamespace(env=self, spec=self.spec))
        self.panel_id, self.handle_id = self.door.find_bodies([geometry.panel, geometry.handle], preserve_order=True)[0]
        self.door_joints = geometry.joints
        self.door_joints_idx = torch.as_tensor(self.door_joints, device=device, dtype=torch.long)
        self.hinge_idx = self.door_joints[0]
        self.drive_joints = self.door_joints[:2]
        self.arm_home = as_torch(self.arm.data.default_joint_pos).clone()
        self.arm_limits = self.tensor(urdf_joint_limits(self.spec["assets"]["robot"])[:6])
        self.arm_placement = as_torch(self.arm.data.default_root_pose).clone()
        self.door_home = as_torch(self.door.data.default_joint_pos).clone()
        self.panel_inertia = as_torch(self.door.data.body_inertia)[0, self.panel_id].clone()
        self.materials = (
            FrictionMaterials(self.door, [self.handle_id]),
            FrictionMaterials(self.arm, self.arm.find_bodies(["link7", "link8"], preserve_order=True)[0]),
        )
        self.contact_sensors = [self.scene[key] for key in ("left", "right", "arm_contact")]
        self.knob_offset = self.tensor(geometry.offset[:3, 3]).expand(count, -1)
        self.hinge_local = self.tensor(geometry.hinge_local).expand(count, -1)
        self.axis_open_w = self.tensor((0., 0., -1.)).expand(count, -1)
        self.grasp_rotation = lm.quat_from_matrix(self.tensor(GRASP_AXES)).expand(count, -1)
        self.friction_scales = self.tensor(FRICTION_BUCKETS)
        self.physics_nominal = self.tensor(NOMINAL)
        self.physics_bounds = self.tensor(tuple(PHYSICS_RANGES.values()))
        self.physics_half_range = (self.physics_bounds[:, 1] - self.physics_bounds[:, 0]) / 2.
        self.handle_goal = float(np.deg2rad(45.))
        self.hinge_goal = float(np.deg2rad(OPEN_DEG))
        self.clear_rad = float(np.deg2rad(CLEAR_DEG))
        self.station_limit = self.tensor(STATION_LIMIT)
        self.stations = self.tensor(np.zeros((count, 3)))
        self.physics = self.physics_nominal.repeat(count, 1)
        self.dr = torch.zeros_like(self.physics)
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.reset_mix = reset_mix
        self.reset_weights = self.tensor(reset_mix)
        if rsi_bank is not None:
            self.rsi_bank = {name: torch.as_tensor(data, device=device) for name, data in rsi_bank.items()}
            self.kinematics = ArmKinematics(self.spec["assets"]["robot"]).to(device)
        self.last = self.tensor(np.zeros((count, ACTION_DIM)))
        self.executed_cmd = torch.zeros_like(self.last)
        self.eval_rows = torch.full((count,), -1, dtype=torch.long, device=device)
        self.previous_action = torch.zeros_like(self.last)
        self.smoothness = self.tensor(np.zeros(count))
        self.hold = torch.zeros(count, dtype=torch.int32, device=device)
        self.max_hold = torch.zeros_like(self.hold)
        self.hold_trace = torch.zeros((count, SUBSTEPS), dtype=torch.int32, device=device)
        self.valid_grasp = torch.zeros(count, dtype=torch.bool, device=device)
        self.grasp_seen = torch.zeros_like(self.valid_grasp)
        self.unlocked = torch.zeros_like(self.valid_grasp)
        self.measured_unlock = torch.zeros_like(self.valid_grasp)
        self.reached = torch.zeros_like(self.valid_grasp)
        self.started_rsi = torch.zeros_like(self.valid_grasp)
        self.rsi_pull = torch.zeros_like(self.valid_grasp)
        self.initialize_reach = torch.zeros_like(self.valid_grasp)
        self.max_handle = torch.zeros_like(self.smoothness)
        self.max_hinge = torch.zeros_like(self.smoothness)
        self.min_d_tcp = torch.zeros_like(self.smoothness)
        self.min_rot_err = torch.zeros_like(self.smoothness)
        self.close_cue_ticks = torch.zeros_like(self.hold)
        self.max_weak_force = torch.zeros_like(self.smoothness)
        self.trace = self.tensor(np.zeros((count, SUBSTEPS, 13)))
        self.forces = self.tensor(np.zeros((count, 3)))
        self.tool_axis = self.tensor((TCP_LENGTH, 0., 0.)).expand(count, -1)
        self.episode_force = torch.zeros_like(self.smoothness)
        self.metric_totals = torch.zeros((2, len(METRICS)), device=device, dtype=torch.float64)
        self._last_measured = None

    def tensor(self, value):
        return torch.as_tensor(value, device=self.device, dtype=torch.float32)

    def relocate_rsi(self, q, old_station, station):
        # Preserve the recorded world TCP when the robot base moves to the sampled station.
        offset = torch.cat((old_station[:, :2] - station[:, :2], torch.zeros_like(station[:, :1])), dim=1)
        zero = offset[:, 2]
        undo_yaw = lm.quat_from_euler_xyz(zero, zero, -station[:, 2].deg2rad())
        yaw_delta = lm.quat_from_euler_xyz(zero, zero, (old_station[:, 2] - station[:, 2]).deg2rad())
        tcp, rotation, jacobian = self.kinematics(q)
        target_tcp = lm.quat_apply(yaw_delta, tcp) + lm.quat_apply(undo_yaw, offset)
        target_rotation = lm.quat_mul(yaw_delta, rotation)
        limits = self.kinematics.limits
        for _ in range(8):
            error = lm.axis_angle_from_quat(lm.quat_mul(target_rotation, lm.quat_conjugate(rotation)))
            q = (q + self.kinematics.solve(jacobian, target_tcp - tcp, error)).clamp(limits[:, 0], limits[:, 1])
            tcp, rotation, jacobian = self.kinematics(q)
        torch._assert_async(((target_tcp - tcp).norm(dim=1) <= 0.01).all(), "RSI relocation IK failed to converge")
        return q

    def _reset_idx(self, ids):
        super()._reset_idx(ids)
        q = self.arm_home[ids].clone()
        door = self.door_home[ids].clone()
        self.started_rsi[ids] = False
        self.rsi_pull[ids] = False
        self.valid_grasp[ids] = False
        self.grasp_seen[ids] = False
        self.unlocked[ids] = False
        sampled_bucket = None
        if self.randomize:
            sample = torch.rand((len(ids), 14), generator=self.rng, device=self.device)
            self.stations[ids] = (2 * sample[:, :3] - 1) * self.station_limit
            lo, hi = self.physics_bounds.T
            self.physics[ids, :5] = lo[:5] + (hi[:5] - lo[:5]) * sample[:, 3:8]
            sampled_bucket = torch.randint(len(FRICTION_BUCKETS), (len(ids),), generator=self.rng, device=self.device)
            self.physics[ids, 5] = self.friction_scales[sampled_bucket]
            jitter = (2 * sample[:, 8:] - 1) * JOINT_JITTER
            q[:, self.ids6_idx] = (q[:, self.ids6_idx] + jitter).clamp(self.arm_limits[:, 0], self.arm_limits[:, 1])
        previous = q[:, self.ids_idx]
        if self.reset_mix != HOME_MIX:
            bank = self.rsi_bank
            draw = torch.rand(len(ids), generator=self.rng, device=self.device)
            category = torch.multinomial(self.reset_weights, len(ids), replacement=True, generator=self.rng)
            phase = (category - 1).clamp_min(0)
            edges = bank["phase_edges"]
            row = edges[phase] + (draw * (edges[phase + 1] - edges[phase])).long()
            forced = self.eval_rows[ids]
            row = torch.where(forced >= 0, forced, row)
            self.eval_rows[ids] = -1
            use_rsi = (category > 0) | (forced >= 0)
            self.started_rsi[ids] = use_rsi
            mask = use_rsi[:, None]
            snapshot = bank["q_arm"][row].clone()
            command = bank["last_cmd"][row].clone()
            if self.randomize:
                relocated = self.relocate_rsi(snapshot[:, :6], bank["station"][row], self.stations[ids])
                command[:, :6] = (command[:, :6] + relocated - snapshot[:, :6]).clamp(
                    self.arm_limits[:, 0], self.arm_limits[:, 1])
                # An in-contact RSI snapshot can tolerate wrist roll about the TCP axis.
                # Independent lateral jumps in a pinched grasp start the solver in penetration.
                wrist_jitter = torch.cat((torch.zeros_like(jitter[:, :5]), jitter[:, 5:]), dim=1)
                perturbation = torch.where((row >= edges[2])[:, None], wrist_jitter, jitter)
                snapshot[:, :6] = (relocated + perturbation).clamp(self.arm_limits[:, 0], self.arm_limits[:, 1])
            else:
                self.stations[ids] = torch.where(mask, bank["station"][row], self.stations[ids])
            q[:, self.arm_joints_idx] = torch.where(mask, snapshot, q[:, self.arm_joints_idx])
            door[:, self.door_joints_idx] = torch.where(mask, bank["q_door"][row], door[:, self.door_joints_idx])
            previous = torch.where(mask, command, previous)
            # Only preserve post-unlock state for pull RSI; bilateral grasp must still be measured in-episode.
            self.rsi_pull[ids] = use_rsi & (row >= edges[2])
            self.unlocked[ids] = self.rsi_pull[ids]
        p = self.physics[ids].contiguous()
        self.dr[ids] = normalize_physics(p, self.physics_nominal, self.physics_half_range)
        apply_door_physics(self.door, self.materials, self.drive_joints, self.panel_id,
                           self.panel_inertia, p, ids, self.friction_scales, bucket=sampled_bucket)

        root = self.arm_placement[ids].clone()
        station = self.stations[ids]
        zero = torch.zeros_like(station[:, 0])
        offset = torch.stack((station[:, 0], station[:, 1], zero), 1)
        root[:, :3] += as_torch(self.scene.env_origins)[ids] + lm.quat_apply(root[:, 3:], offset)
        root[:, 3:] = lm.quat_mul(root[:, 3:], lm.quat_from_euler_xyz(zero, zero, station[:, 2].deg2rad()))
        self.arm.write_root_pose_to_sim_index(root_pose=root, env_ids=ids)
        self.arm.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q), env_ids=ids)
        target = q.clone()
        target[:, self.arm_joints_idx] = torch.cat((previous, previous[:, 6:]), dim=1)
        self.arm.set_joint_position_target_index(target=target, env_ids=ids)
        self.door.write_joint_state_to_sim_index(position=door, velocity=torch.zeros_like(door), env_ids=ids)
        self.last[ids] = previous
        self.previous_action[ids] = 0.
        self.hold[ids] = 0
        self.max_hold[ids] = 0
        self.measured_unlock[ids] = False
        self.reached[ids] = False
        self.initialize_reach[ids] = True
        self.close_cue_ticks[ids] = 0
        self.max_handle[ids] = door[:, self.door_joints[1]].clamp(min=0.)
        self.max_hinge[ids] = door[:, self.hinge_idx].clamp(min=0.)
        self.episode_force[ids] = 0.
        self.max_weak_force[ids] = 0.
        self.forces[ids] = 0.
        rsi_starts = self.started_rsi[ids].sum()
        self.metric_totals[:, -1] += torch.stack((len(ids) - rsi_starts, rsi_starts))

    def _measure(self, *, need_panel=True):
        return measure_workcell_frames(
            self.arm, self.door, self.mount_id, self.tool_id, self.panel_id, self.handle_id,
            self.knob_offset, need_panel=need_panel)

    def _record_substep(self, substep):
        l, r, arm = [sensor.data for sensor in self.contact_sensors]
        self.forces[:, 0] = as_torch(l.normal_force_matrix_w)[:, 0, 0].norm(dim=1)
        self.forces[:, 1] = as_torch(r.normal_force_matrix_w)[:, 0, 0].norm(dim=1)
        self.forces[:, 2] = as_torch(arm.net_normal_forces_w).norm(dim=2).amax(dim=1)
        qd = as_torch(self.arm.data.joint_vel)[:, self.ids6_idx]
        physical = as_torch(self.door.data.joint_pos)[:, self.door_joints_idx]
        final_substep = substep == SUBSTEPS - 1
        xyz, quat, knob, panel_quat = self._measure(need_panel=final_substep)
        if final_substep:
            self._last_measured = (quat, panel_quat)
        distance = (knob - xyz - lm.quat_apply(quat, self.tool_axis)).norm(dim=1)
        self.trace[:, substep] = torch.cat((physical[:, :2].rad2deg(), physical[:, 2:3], self.forces[:, :2],
                                            distance[:, None], self.forces[:, 2:3], qd), 1)
        self.hold = torch.where(self.trace[:, substep, 0] >= OPEN_DEG, self.hold + 1, 0)
        self.hold_trace[:, substep] = self.hold

    def _pre_physics_step(self, actions):
        assert actions.shape == (self.num_envs, ACTION_DIM), f"Invalid teacher action shape {actions.shape}"
        torch._assert_async(torch.isfinite(actions).all(), "nonfinite teacher action")
        self.substep = 0
        actions = actions.clamp(-1., 1.)
        self.smoothness = (actions - self.previous_action).square().sum(dim=1)
        self.previous_action.copy_(actions)
        q = as_torch(self.arm.data.joint_pos)[:, self.ids6_idx]
        target = joint_target(q, self.last[:, 6], actions, MAX_LEAD, OPEN)
        target[:, :6] = target[:, :6].clamp(self.arm_limits[:, 0], self.arm_limits[:, 1])
        self.last.copy_(target)
        self.executed_cmd.copy_(self.last)
        self.arm.set_joint_position_target_index(target=self.last[:, :6].contiguous(), joint_ids=self.ids[:6])
        self.arm.set_joint_position_target_index(target=self.last[:, 6:].repeat(1, 2), joint_ids=self.fingers)

    def _apply_action(self):
        # DirectRLEnv calls this just before each substep. Sample the finished substep before the next write.
        if self.substep > 0:
            self._record_substep(self.substep - 1)
        self.substep += 1

    def _get_dones(self):
        assert self.substep == SUBSTEPS
        self._record_substep(SUBSTEPS - 1)
        t = self.trace
        torch._assert_async(torch.isfinite(t).all(), "nonfinite PhysX substep")
        self.max_single_finger_n = t[:, :, 3:5].amax(dim=(1, 2))
        self.max_arm_collision_n = t[:, :, 6].amax(dim=1)
        self.peak_joint_vel_rad_s = t[:, :, 7:].abs().amax(dim=(1, 2))
        self.overspeed = self.peak_joint_vel_rad_s > SPEED_LIMIT
        (self.valid_grasp, self.instant_unlock, self.first_grasp, self.first_unlock,
         self.min_bilateral_n) = update_grasp_unlock(t, self.last[:, 6] == 0., self.grasp_seen, self.unlocked)
        self.measured_unlock |= self.valid_grasp & self.instant_unlock
        peak_force = torch.maximum(self.episode_force, self.max_single_finger_n)
        self.success = ((self.hold_trace >= HOLD_TICKS).any(dim=1) & self.grasp_seen
                        & self.unlocked & ~self.overspeed & (peak_force <= MAX_CONTACT_FORCE_N))
        timed_out = (self.episode_length_buf >= self.max_episode_length) & ~self.success & ~self.overspeed
        return self.success | self.overspeed, timed_out

    def _get_rewards(self):
        distance = self.trace[:, -1, 5]
        reach_progress = (self.min_d_tcp - distance).relu()
        self.min_d_tcp = torch.minimum(self.min_d_tcp, distance)
        quat, panel_quat = self._last_measured
        rot_err = self.approach_rotation_error(quat, lm.quat_mul(panel_quat, self.grasp_rotation))
        align_progress = (self.min_rot_err - rot_err).relu() * (distance < .20) * ~self.grasp_seen
        self.min_rot_err -= align_progress
        weak_force = (self.min_bilateral_n * (self.trace[:, :, 5] <= GRASP_DISTANCE)).amax(dim=1)
        weak_force = (weak_force / GRASP_FORCE).clamp(max=1.) * (self.last[:, 6] == 0.)
        weak_progress = (weak_force - self.max_weak_force).relu()
        self.max_weak_force = torch.maximum(self.max_weak_force, weak_force)
        self.reached |= (self.trace[:, :, 5] <= GRASP_DISTANCE).any(dim=1)
        hinge, handle = self.trace[:, :, :2].amax(dim=1).deg2rad().unbind(dim=1)
        handle_goal, hinge_goal, clearance = self.handle_goal, self.hinge_goal, self.clear_rad
        handle_progress = (handle.clamp(max=handle_goal) - self.max_handle.clamp(max=handle_goal)).relu() / handle_goal
        handle_progress *= self.valid_grasp
        before_clear = (hinge.clamp(max=clearance) - self.max_hinge.clamp(max=clearance)).relu()
        after_clear = (hinge.clamp(max=hinge_goal) - self.max_hinge.clamp(min=clearance, max=hinge_goal)).relu()
        pulling = self.valid_grasp & self.instant_unlock
        hinge_progress = (before_clear * pulling + after_clear * self.unlocked) / hinge_goal
        self.max_handle = torch.maximum(self.max_handle, handle)
        self.max_hinge = torch.maximum(self.max_hinge, hinge)
        hold_level = self.hold_trace.amax(dim=1).clamp(max=HOLD_TICKS)
        hold_progress = (hold_level - self.max_hold).clamp_min(0) * self.unlocked / SUBSTEPS
        self.max_hold = torch.maximum(self.max_hold, hold_level)
        old_peak = self.episode_force
        self.episode_force = torch.maximum(self.episode_force, self.max_single_finger_n)
        force_cost = 8. * (torch.tanh((self.episode_force - 200.).relu() / 250.)
                           - torch.tanh((old_peak - 200.).relu() / 250.))
        attenuation = 1. / (1. + (self.max_single_finger_n - 350.).relu() / 350.)
        done = self.reset_terminated | self.reset_time_outs
        cohorts = torch.stack((done & ~self.started_rsi, done & self.started_rsi)).to(torch.float64)
        indicators = torch.stack((
            done.to(torch.float64), self.success.to(torch.float64), self.overspeed.to(torch.float64),
            self.reached.to(torch.float64), self.grasp_seen.to(torch.float64),
            self.measured_unlock.to(torch.float64), self.episode_force.to(torch.float64),
        ), dim=1)
        self.metric_totals[:, :-1] += cohorts @ indicators
        open_grip = self.last[:, 6] > 0.
        guided_grip = (distance > .025) & open_grip & ~self.grasp_seen
        close_cue = (distance <= GRASP_DISTANCE) & (rot_err < .35) & ~open_grip & (self.close_cue_ticks < 5)
        self.close_cue_ticks += close_cue
        hinge_vel = as_torch(self.door.data.joint_vel)[:, self.hinge_idx]
        pull_hint = .004 * hinge_vel.relu().tanh() * (pulling | ((hinge >= clearance) & self.unlocked))
        remaining = self.max_episode_length - self.episode_length_buf
        grasp_drop_cost = 1.0 * (self.rsi_pull & (hinge < clearance) & ~self.valid_grasp)
        return (
            attenuation * (15.0 * reach_progress + 4.0 * align_progress + .75 * weak_progress
                           + .002 * guided_grip + .04 * close_cue
                           + 5.0 * self.first_grasp + 18.0 * handle_progress + 12.0 * self.first_unlock
                           + 65.0 * hinge_progress + pull_hint + .8 * hold_progress
                           + (80.0 + .15 * remaining) * self.success)
            - force_cost - grasp_drop_cost - 0.05 * torch.tanh((self.max_arm_collision_n - 2.).relu() / 50.)
            - 0.10 * (self.peak_joint_vel_rad_s - 2.5).relu().clamp(max=3.) - 15.0 * self.overspeed
            - 0.005 * self.smoothness
        )

    def approach_rotation_error(self, tool, grasp):
        return lm.axis_angle_from_quat(lm.quat_mul(lm.quat_conjugate(tool), grasp)).norm(dim=1)

    def _get_observations(self):
        q = as_torch(self.arm.data.joint_pos)[:, self.ids_idx]
        obs, quat, grasp = build_teacher_obs(
            self.arm, self.door, self.mount_id, self.tool_id, self.panel_id, self.handle_id,
            self.ids6_idx, self.door_joints_idx, self.hinge_idx, torch.cat((q, self.last - q), dim=1),
            self.forces, self.dr, self.knob_offset, self.hinge_local, self.grasp_rotation, self.axis_open_w,
            self.valid_grasp, self.unlocked, self.grasp_seen | self.rsi_pull, self.clear_rad)
        distance = obs[:, OBS_SLICES["knob_rel_tcp"]].norm(dim=1)
        rot_err = self.approach_rotation_error(quat, grasp).clamp(max=1.)
        self.min_d_tcp = torch.where(self.initialize_reach, distance, self.min_d_tcp)
        self.min_rot_err = torch.where(self.initialize_reach, rot_err, self.min_rot_err)
        self.initialize_reach.zero_()
        return {"policy": obs}
