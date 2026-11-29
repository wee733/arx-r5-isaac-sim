"""Fixed-base PhysX workcell and its single actuator/observation step."""

import numpy as np
from door_stack.sim.workcell_manifest import assemble_workcell
from scipy.spatial.transform import Rotation

from door_stack.control.position import PositionCommand


def prepare_stage():
    import omni.usd
    # env.close() closes Kit's stage. Arena seeds Replicator on the stage
    # before constructing the next SimulationContext.
    usd = omni.usd.get_context()
    if usd.get_stage() is None:
        usd.new_stage()
        if usd.get_stage() is None:
            raise RuntimeError("failed to create a USD stage for the next workcell")


def offset_pose(pose, offset):
    rot = Rotation.from_quat(pose["quaternion_xyzw"])
    pose["position"] = (pose["position"] + rot.apply([offset[0], offset[1], 0])).tolist()
    pose["quaternion_xyzw"] = (rot * Rotation.from_euler("z", offset[2], degrees=True)).as_quat().tolist()


def open_workcell(config, seed, with_cameras):
    import gymnasium as gym
    env_id, cfg, kwargs = config
    if not with_cameras:
        cfg.observations.camera_obs = None
        for name in ("wrist_camera", "ego_camera", "overview_camera"):
            setattr(cfg.scene, name, None)
    cfg.seed = seed
    cfg.recorders = None
    cfg.terminations.success = None
    env = gym.make(env_id, cfg=cfg, **kwargs).unwrapped
    env.reset()
    return env


def build_fixed(manifest_path, asset_root, control, seed, offset, *, with_cameras=True):
    from door_stack.sim.env_door import build
    prepare_stage()
    spec = assemble_workcell(manifest_path, asset_root, "fixed")
    offset_pose(spec["assets"]["robot"]["initial_pose"], offset)
    config = build(spec, 1, name="DoorStack-Fixed-v0", ego_camera={}, policy_hz=control.policy_hz)
    return open_workcell(config, seed, with_cameras)


class FixedStep:
    """Advance PhysX and sample sensed velocities after each scene-buffer update."""
    def __init__(self, env, control, *, joint_names=tuple(f"joint{i}" for i in range(1, 7))):
        from door_stack.sim.acceptance import as_numpy
        self.env, self.control = env, control
        self.robot = env.scene["robot"]
        self.ids, names = self.robot.find_joints(list(joint_names), preserve_order=True)
        if names != list(joint_names):
            raise ValueError(f"controlled arm joints differ from the workcell: {names}")
        self.shape = PositionCommand(control, as_numpy(self.robot.data.joint_pos)[0, self.ids])
        self.tick = 0

    def execute(self, action, *, substep_observer=None):
        import torch
        from door_stack.sim.acceptance import as_numpy
        from door_stack.sim.recorders import read_physical_state
        env, robot = self.env, self.robot
        if action.shape != (8,) or not np.isfinite(action).all():
            raise ValueError("expected finite mount-frame XYZ, XYZW, gripper action")
        env.action_manager.process_action(torch.as_tensor(action[None], device=env.device, dtype=torch.float32))
        samples = []
        for _ in range(self.control.substeps):
            env.action_manager.apply_action()
            raw = as_numpy(robot.actuators.target_command.position)[0, self.ids].copy()
            target = self.shape.step(raw)
            if self.control.shape_position:
                robot.set_joint_position_target_index(target=torch.as_tensor(target[None], device=env.device,
                    dtype=torch.float32), joint_ids=self.ids)
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(dt=env.physics_dt)
            velocity = as_numpy(robot.data.joint_vel)[0, self.ids].copy()
            if not np.isfinite(velocity).all():
                raise ValueError("nonfinite 120 Hz arm velocity")
            self.tick += 1
            samples.append((self.tick, raw, target.copy(), velocity))
            if substep_observer is not None:
                substep_observer(self.tick, read_physical_state(env))
        return samples, read_physical_state(env)
