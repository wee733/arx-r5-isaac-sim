import io

import h5py
import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from door_stack.teacher.feedback_expert import alignment_command, interpolate, pose_action
from door_stack.teacher.recording import append_camera


def test_feedback_reverses_action_for_opposite_measured_offsets():
    desired = np.eye(4)
    offsets = [np.array([.02, 0., -.01]), np.array([-.02, 0., .01])]
    for offset in offsets:
        observed = desired.copy()
        observed[:3, 3] = offset
        command = alignment_command(observed, desired, .002)
        travel = command[:3, 3] - offset
        assert np.dot(travel, -offset) > 0
        assert np.linalg.norm(travel) == pytest.approx(.002)
        assert np.linalg.norm(command[:3, 3]) < np.linalg.norm(offset)


def test_interpolation_reaches_requested_quaternion_and_preserves_gripper():
    start, goal = np.eye(4), np.eye(4)
    goal[:3, 3] = [.3, -.2, .1]
    goal[:3, :3] = Rotation.from_euler("z", 172, degrees=True).as_matrix()
    commands = np.array([pose_action(p, .028) for p in interpolate(start, goal, 9)])
    assert np.allclose(commands[-1], pose_action(goal, .028))
    assert np.allclose(np.linalg.norm(commands[:, 3:7], axis=1), 1.)
    assert np.allclose(commands[:, 7], .028)


def test_camera_envelope_is_rgb_decodable_and_rejects_blank(tmp_path):
    frame = np.zeros((16, 30, 3), np.uint8)
    frame[:, :15, 0] = 255
    frame[:, 15:, 2] = 255
    with h5py.File(tmp_path / "e.h5", "w") as f:
        append_camera(f, "wrist_rgb", frame)
        ds = f["wrist_rgb"]
        assert ds.attrs["encoding"] == "jpeg"
        assert (ds.attrs["height"], ds.attrs["width"]) == frame.shape[:2]
        decoded = np.asarray(Image.open(io.BytesIO(ds[0].tobytes())))
        assert decoded[7, 4, 0] > 230 and decoded[7, 25, 2] > 230
        with pytest.raises(ValueError, match="invalid"):
            append_camera(f, "ego_rgb", np.zeros_like(frame))


def test_wire_replay_requires_actual_persisted_7d_actions(tmp_path):
    from door_stack.teacher.collect import export_actions
    from door_stack.contracts.pose_codec import decode

    with h5py.File(tmp_path / "episode.h5", "w") as file:
        ep = file.create_group("episode")
        ep.create_dataset("executed_action", data=[[.1, .2, .3, .5, .5, .5, .5, .028]])
        export_actions(ep, tmp_path / "wire_actions.npy")
    wire = np.load(tmp_path / "wire_actions.npy", allow_pickle=False)
    assert wire.shape == (1, 7) and wire.dtype == np.float32
    assert np.allclose(decode(wire), [[.1, .2, .3, .5, .5, .5, .5, .028]])
    with pytest.raises(ValueError, match="rotation_vector"):
        decode(np.ones((5, 8)))


def test_batch_resume_rejects_mismatched_injected_displacement(tmp_path):
    import argparse
    import json
    from door_stack.teacher.batch import run_batch

    source = "fixed_train_0005"
    trial = tmp_path / source
    trial.mkdir()
    receipt = {"condition": "B", "reset_seed": 14, "passed": True}
    (trial / "result.json").write_text(json.dumps(receipt))
    with h5py.File(trial / "episode.h5","w") as f:
        f.create_group("episode").attrs.update(source_id=source, split="training", condition="B", reset_seed=14,
                                              disturbance_m=.045)
    stations = tmp_path / "stations.json"
    stations.write_text(json.dumps({"stations": {"training": [{"source": source}]}}))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([{"source_id": source, "seed": 14, "disturbance_m": 0.}]))
    args = argparse.Namespace(batch_phase="collect", batch_root=tmp_path, stations=stations, batch_plan=plan,
                              physics_only=False, condition="B", qualified_source=None, control_gate=None)
    with pytest.raises(ValueError, match="registered trial"):
        run_batch(args)
    args.qualified_source = trial / "episode.h5"
    with pytest.raises(ValueError, match="supplied together"):
        run_batch(args)


def test_takeover_is_triggered_only_by_measured_off_target_behavior():
    from door_stack.teacher.sim_dagger import failure_case
    assert failure_case([[.035, .012, .3]], 30)["reason"] == "closed_off_target"
    assert failure_case([[.035, .012, 8.0]], 30) is None
    assert failure_case([[.002, .011, 0.1]], 30) is None
    assert failure_case([[.035, .03, 0.]]*14, 30) is None
    assert failure_case([[.035, .03, 0.]]*15, 30)["reason"] == "stalled_off_target"
    assert failure_case([[val, .03, 0.] for val in np.linspace(.04,.016,15)], 30) is None


def test_policy_recovery_centers_open_fingers_before_insertion():
    from door_stack.teacher.sim_dagger import centered_command
    goal = np.eye(4)
    sensed = np.eye(4)
    sensed[:3, 3] = [-.0336, -.0129, .0145]
    sensed[:3, :3] = Rotation.from_euler("y", 6., degrees=True).as_matrix()
    cmd = centered_command(sensed, goal)
    travel = cmd[:3, 3] - sensed[:3, 3]
    assert travel @ -sensed[:3, 3] > 0
    assert travel[0] == pytest.approx(0.)
    assert np.linalg.norm(travel) == pytest.approx(.0014)
    slew = Rotation.from_matrix(sensed[:3, :3]).inv() * Rotation.from_matrix(cmd[:3, :3])
    assert np.degrees(slew.magnitude()) == pytest.approx(.35)
    sensed[:3, 3] = [-.03, 0., 0.]
    advance = centered_command(sensed, goal)[:3, 3] - sensed[:3, 3]
    np.testing.assert_allclose(advance, [.0014, 0., 0.], atol=1e-8)
