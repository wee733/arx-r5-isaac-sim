"""Sensor readback at the measured wrist mount."""
import time
import numpy as np
from scipy.spatial.transform import Rotation


class MountedCamera:
    """Preserve the trained link6 mount and render from actual articulation poses."""

    def __init__(self, env):
        self.env = env
        self.mount = np.asarray(env.cfg.arx_wrist_mount, dtype=float)

    def render(self) -> dict:
        import torch
        from scipy.spatial.transform import Rotation

        from .lab_tensors import as_torch

        env = self.env
        robot = env.scene['robot']
        ids, _ = robot.find_bodies(['link6'], preserve_order=True)
        state = as_torch(robot.data.body_link_state_w)[0, ids[0]].cpu().numpy()
        tool = np.eye(4)
        tool[:3, :3] = Rotation.from_quat(state[3:7]).as_matrix()
        tool[:3, 3] = state[:3]
        expected = tool @ self.mount
        quat = Rotation.from_matrix(expected[:3, :3]).as_quat()
        sensor = env.scene.sensors['wrist_camera']
        sensor.set_world_poses(
            torch.as_tensor(expected[:3, 3][None], dtype=torch.float32, device=env.device),
            torch.as_tensor(quat[None], dtype=torch.float32, device=env.device), convention='opengl')
        env.sim.render()
        sensor.update(0., force_recompute=True)
        for name in ('overview_camera', 'ego_camera'):
            if name in env.scene.sensors:
                env.scene.sensors[name].update(0., force_recompute=True)
        position = as_torch(sensor.data.pos_w)[0].cpu().numpy()
        actual = Rotation.from_quat(as_torch(sensor.data.quat_w_opengl)[0].cpu().numpy()).as_matrix()
        error = {'position_error_m': float(np.linalg.norm(position - expected[:3, 3])),
                 'rotation_error_rad': float(Rotation.from_matrix(
                     actual.T @ expected[:3, :3]).magnitude())}
        if error['position_error_m'] > 1e-4 or error['rotation_error_rad'] > 1e-3:
            raise RuntimeError(f'live wrist camera mount mismatch: {error}')
        return error

    def size(self, name: str) -> tuple[int, int]:
        """Return (width, height) of a scene camera."""
        cfg = self.env.scene.sensors[name].cfg
        return int(cfg.width), int(cfg.height)

    def rgb(self, name: str) -> np.ndarray:
        from .lab_tensors import as_torch
        return as_torch(self.env.scene.sensors[name].data.output['rgb'])[0, ..., :3].cpu().numpy().copy()


def prepare_rgb(env, session):
    """Wait for both render products on the reset pose without issuing actions or physics steps."""
    from door_stack.sim.acceptance import as_numpy
    from door_stack.sim.recorders import _expected_camera_pose, _tensor

    wrist = env.scene.sensors["wrist_camera"]
    transform = _expected_camera_pose(env)
    wrist.set_world_poses(_tensor(env, transform[:, :3, 3]),
                         _tensor(env, Rotation.from_matrix(transform[:, :3, :3]).as_quat()),
                         convention="opengl")

    def physical_snapshot():
        return np.concatenate([as_numpy(env.scene[name].data.joint_pos).ravel().copy()
                               for name in ("robot", "door")])
    before = physical_snapshot()
    start = time.monotonic()
    previous = [-1, -1]
    attempts, consecutive = [], 0
    while consecutive < 2:
        env.sim.render()
        ids, spans = [], []
        for camera in ("wrist", "ego"):
            sensor = env.scene.sensors[camera + "_camera"]
            sensor.update(0., force_recompute=True)
            rgb = as_numpy(sensor.data.output["rgb"])[0, ..., :3]
            if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
                raise ValueError(f"invalid {camera} reset render product")
            ids.append(int(as_numpy(env.scene.sensors[camera + "_camera"].frame)[0]))
            spans.append(int(np.ptp(rgb)))
        if any(cur <= old for cur, old in zip(ids, previous)):
            raise RuntimeError("stale reset render product")
        previous = ids
        consecutive = consecutive + 1 if min(spans) > 0 else 0
        attempts.append({"frame_ids": ids, "pixel_spans": spans})
        if time.monotonic() - start > 15:
            raise RuntimeError(f"reset render products did not become ready: {attempts[-1]}")
    if session.tick != 0 or not np.array_equal(before, physical_snapshot()):
        raise RuntimeError("physics advanced during stationary render-product initialization")
    return {"render_frames": attempts, "physics_steps": 0,
                                       "elapsed_s": time.monotonic() - start}
