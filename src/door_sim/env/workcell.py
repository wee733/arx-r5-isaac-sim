import numpy as np
import torch
from scipy.spatial.transform import Rotation

from autodata_utils.tensor_utils import as_torch

from door_sim.assets.workcell import load_workcell
from .contract import clamp_joint_target, finite, ik_joint_target, matrices, pose_vector, state, urdf_joint_limits
from .physical import DoorSensors
from .scene import build


def tensor(array):
    return torch.as_tensor(np.ascontiguousarray(array), dtype=torch.float32)


class Workcell:
    def __init__(self, count, seed):
        self.config, self.spec = load_workcell()
        self.env = build(self.spec, count, seed)
        self.arm = self.env.scene["robot"]
        self.ids = self.arm.find_joints([f"joint{i}" for i in range(1, 8)], preserve_order=True)[0]
        self.finger_ids = self.arm.find_joints(["joint7", "joint8"], preserve_order=True)[0]
        self.joint_limits = urdf_joint_limits(self.spec["assets"]["robot"])
        self.max_lead = float(self.config["max_joint_lead_rad"])
        self.wrist = np.asarray(self.spec["camera"]["mount_transform"])
        self.ego = matrices(np.array([.10, 0., .12]), Rotation.from_euler("y", -20., degrees=True))
        self.sensors = DoorSensors(self)
        self.alpha = -np.expm1(-1 / (self.config["policy_hz"] * self.config["ik_smoothing_s"]))

    def body(self, asset_name, name):
        asset = self.env.scene[asset_name]
        index, = asset.find_bodies([name])[0]
        pose = finite(asset.data.body_link_state_w.numpy()[:, index], name + " pose sensor")
        return matrices(pose[:, :3], Rotation.from_quat(pose[:, 3:7]))

    def q(self):
        return finite(self.arm.data.joint_pos.numpy()[:, self.ids].copy(), "encoders")

    def reset(self, seed, offsets):
        # Default joint state stays at the physical home. Only the fixed installation varies by station.
        placement = self.spec["assets"]["robot"]["initial_pose"]
        base = Rotation.from_quat(placement["quaternion_xyzw"])
        xy = np.column_stack((offsets[:, :2], np.zeros(len(offsets))))
        position = np.asarray(placement["position"]) + base.apply(xy)
        rotation = (base * Rotation.from_euler("z", offsets[:, 2:3], degrees=True)).as_quat()
        self.arm.data.default_root_pose.torch.copy_(tensor(np.column_stack((position, rotation))))
        self.env.reset(seed=seed)
        self.mount = self.body("robot", "base_link")
        placed = position + as_torch(self.env.scene.env_origins).cpu().numpy()
        np.testing.assert_allclose(self.mount[:, :3, 3], placed, atol=1e-4)
        np.testing.assert_allclose(self.mount[:, :3, :3], Rotation.from_quat(rotation).as_matrix(), atol=1e-4)
        self.last = self.q()
        self.last_camera_ids = np.full((2, len(offsets)), -1)
        # RTX can publish empty render products during startup. Render at rest until both are ready.
        for _ in range(30):
            rgb = self.images()
            if all(np.ptp(view, axis=(1, 2, 3)).all() for view in rgb):
                return
        raise RuntimeError("stationary RGB sensors did not initialize")

    def images(self):
        camera_poses = (self.body("robot", "link6") @ self.wrist, self.mount @ self.ego)
        scene = self.env.scene
        for name, pose, convention in zip(("wrist", "ego"), camera_poses, ("opengl", "world"), strict=True):
            scene[name].set_world_poses(tensor(pose[:, :3, 3]), tensor(Rotation.from_matrix(pose[:, :3, :3]).as_quat()),
                                        convention=convention)
        self.env.sim.render()
        images = []
        for index, name in enumerate(("wrist", "ego")):
            sensor = scene[name]
            sensor.update(0., force_recompute=True)
            frames = as_torch(sensor.frame).cpu().numpy()
            if (frames <= self.last_camera_ids[index]).any():
                raise RuntimeError(f"stale {name} camera")
            self.last_camera_ids[index] = frames
            images.append(as_torch(sensor.data.output["rgb"]).cpu().numpy()[..., :3].copy())
        return images

    def observe(self):
        wrist, ego = self.images()
        q = self.q()
        eef = pose_vector(np.linalg.solve(self.mount, self.body("robot", "link6")))
        return dict(wrist_rgb=wrist, ego_rgb=ego, q_meas=q, eef_meas=eef, state=state(q, self.last, eef))

    def ik(self, action):
        self.env.action_manager.process_action(tensor(action))
        self.env.action_manager.apply_action()
        raw = finite(self.arm.actuators.target_command.position.numpy()[:, self.ids[:6]], "Isaac Lab IK target")
        target = ik_joint_target(self.q()[:, :6], self.last[:, :6], raw, self.alpha, self.config["max_joint_lead_rad"])
        return np.column_stack((target, action[:, 7])).astype(np.float32)

    def step(self, joint):
        joint = clamp_joint_target(self.q(), finite(np.asarray(joint, dtype=np.float32), "joint target"),
                                   self.joint_limits, self.max_lead)
        self.arm.set_joint_position_target_index(target=tensor(joint[:, :6]), joint_ids=self.ids[:6])
        self.arm.set_joint_position_target_index(target=tensor(np.repeat(joint[:, 6:], 2, axis=1)), joint_ids=self.finger_ids)
        self.last = joint.copy()
        samples = []
        for _ in range(4):
            self.env.scene.write_data_to_sim()
            self.env.sim.step(render=False)
            self.env.scene.update(dt=self.env.physics_dt)
            velocity = self.arm.data.joint_vel.numpy()[:, self.ids[:6]].copy()
            samples.append(self.sensors.read(velocity))
        return np.stack(samples, axis=1)
