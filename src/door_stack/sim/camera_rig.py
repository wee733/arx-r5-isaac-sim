"""Sensor readback at the measured wrist mount."""
import time
import numpy as np
from scipy.spatial.transform import Rotation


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
        # A cold render can block longer than the readiness timeout. Its valid
        # output still counts toward the two consecutive stationary frames.
        if not consecutive and time.monotonic() - start > 15:
            raise RuntimeError(f"reset render products did not become ready: {attempts[-1]}")
    if session.tick != 0 or not np.array_equal(before, physical_snapshot()):
        raise RuntimeError("physics advanced during stationary render-product initialization")
    return {"render_frames": attempts, "physics_steps": 0,
                                       "elapsed_s": time.monotonic() - start}
