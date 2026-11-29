from types import SimpleNamespace

import numpy as np
import pytest

from door_stack.sim import camera_rig, recorders


class Camera:
    def __init__(self, frames, ids):
        self.images = iter(frames)
        self.ids = iter(ids)
        self.data = SimpleNamespace(output={})

    def update(self, dt, force_recompute):
        assert dt == 0 and force_recompute
        self.frame = [next(self.ids)]
        span = next(self.images)
        self.data.output["rgb"] = np.array([[[[0, 0, span]]]], dtype=np.uint8)

    def set_world_poses(self, position, orientation, convention):
        assert convention == "opengl"


def reset(monkeypatch, wrist, ego, ids, move=False):
    clock = SimpleNamespace(now=0.)
    joints = np.zeros((1, 2))
    physical = SimpleNamespace(data=SimpleNamespace(joint_pos=joints))
    sensors = dict(wrist_camera=Camera(wrist, ids), ego_camera=Camera(ego, ids))

    class Scene(dict):
        pass

    scene = Scene(robot=physical, door=physical)
    scene.sensors = sensors

    def render():
        clock.now += 17.
        if move:
            joints[0, 0] += .01

    env = SimpleNamespace(scene=scene, sim=SimpleNamespace(render=render))
    monkeypatch.setattr(camera_rig, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(recorders, "_expected_camera_pose", lambda _: np.eye(4)[None])
    monkeypatch.setattr(recorders, "_tensor", lambda _, data: data)
    return camera_rig.prepare_rgb(env, SimpleNamespace(tick=0))


def test_cold_stationary_render_accepts_two_real_frames(monkeypatch):
    report = reset(monkeypatch, [253, 249], [250, 251], [2, 3])
    assert report["elapsed_s"] == 34
    assert report["physics_steps"] == 0
    assert [r["frame_ids"] for r in report["render_frames"]] == [[2, 2], [3, 3]]


@pytest.mark.parametrize(
    "wrist,ego,ids,move,error",
    [([4], [0], [2], False, "did not become ready"),
     ([4, 4], [3, 3], [2, 2], False, "stale"),
     ([4, 4], [3, 3], [2, 3], True, "physics advanced")],
)
def test_cold_render_still_rejects_invalid_evidence(monkeypatch, wrist, ego, ids, move, error):
    with pytest.raises(RuntimeError, match=error):
        reset(monkeypatch, wrist, ego, ids, move)
