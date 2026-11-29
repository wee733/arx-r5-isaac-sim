import h5py
import numpy as np
import pytest

from door_stack.contracts.pose_codec import decode, encode
from door_stack.teacher.collect import export_actions
from door_stack.teacher.loaded_takeover import LoadedTrial, same_finger_forces, strictly_unlocked


def test_export_preserves_exact_recorded_policy_and_feedback_wire(tmp_path):
    wire = np.array([[.1, 0., .54, -.00554022, -.48831934, .0090309, .028],
                     [0., 0., .56, .0030971377, .21466397, -.27631992, 0.]], np.float32)
    # Pick a rotation whose lower-precision stored quaternion cannot regenerate its exact wire.
    rng = np.random.default_rng(17)
    wire[1, 3:6] = rng.normal(size=3)
    for _ in range(10):
        if not np.array_equal(encode(decode(wire)), wire):
            break
        wire[1, 3:6] = rng.normal(size=3)
    assert not np.array_equal(encode(decode(wire)), wire)
    with h5py.File(tmp_path / "episode.h5", "x") as f:
        ep = f.create_group("episode")
        ep.create_dataset("executed_action", data=decode(wire))
        ep.create_group("loaded").create_dataset("wire_action", data=wire)
        export_actions(ep, tmp_path / "wire_actions.npy")
    np.testing.assert_array_equal(np.load(tmp_path / "wire_actions.npy"), wire)


def test_native_contact_precision_preserves_unloaded_readings_and_limits():
    expected = np.array([1., 20., -25.], dtype=np.float32)
    shift = np.nextafter(expected, np.inf, dtype=np.float32)
    loaded = np.array([False, True, True])
    assert not same_finger_forces(shift, expected, loaded=loaded, max_newtons=3.814697265625e-6)
    shift[0] = expected[0]
    assert same_finger_forces(shift, expected, loaded=loaded, max_newtons=3.814697265625e-6)
    shift = np.nextafter(np.nextafter(shift, np.inf, dtype=np.float32), np.inf, dtype=np.float32)
    shift[0] = expected[0]
    assert not same_finger_forces(shift, expected, loaded=loaded, max_newtons=3.814697265625e-6)
    shift[2] = np.nan
    assert not same_finger_forces(shift, expected, loaded=loaded, max_newtons=3.814697265625e-6)


@pytest.mark.parametrize("angle,latch,passed", [(43.49,.016,False), (45.,.01539,False), (43.5,.0154,True)])
def test_loaded_unlock_requires_handle_angle_and_latch_retraction(angle, latch, passed):
    assert bool(strictly_unlocked(np.array([0., np.deg2rad(angle), latch]))) is passed


def test_loaded_expert_dispatches_generated_command_once_through_wire():
    class Recorder:
        def send(self, wire, phase):
            self.dispatched = wire, phase
    recorder = Recorder()
    action = np.array([.1, 0., .5, .5, -.5, .5, .5, 0.], np.float32)
    LoadedTrial.step(recorder, action, action, "loaded_unlock")
    np.testing.assert_array_equal(recorder.dispatched[0], encode(action[None])[0])
    assert recorder.dispatched[1] == "loaded_unlock"


def test_prefix_rejects_single_ulp_change_in_loaded_left_knob_vector(tmp_path):
    from types import SimpleNamespace
    from door_stack.teacher.loaded_takeover import LoadedPrefix

    vectors = np.zeros((4, 2, 2, 3), dtype=np.float32)
    vectors[:, :, 0, 0] = 24.
    native = {"tick": np.arange(1, 5), "door_joint_pos": np.zeros((4, 3), np.float32),
              "arm_contacts": np.zeros((4, 6, 3), np.float32), "camera_clearance": np.ones(4),
              "finger_contacts": vectors, "wire_action": np.zeros((1, 7), np.float32),
              "input_action": np.zeros((1, 8), np.float32), "arm_velocity": np.zeros((4, 6), np.float32),
              "pre_state": np.zeros((1, 13), np.float32)}
    prefix = LoadedPrefix({}, tmp_path, tmp_path, native, "", np.full((4, 2), 24., np.float32), "")
    observed = vectors.copy()
    observed[0, 0, 0, 0] = np.nextafter(np.float32(24.), np.float32(25.))
    trial = SimpleNamespace(replay_substeps={**native, "finger_contacts": observed},
                            velocities=[native["arm_velocity"]], input=native["input_action"],
                            episode={"obs_pre/state": native["pre_state"]}, events={})
    with pytest.raises(AssertionError):
        prefix.confirm(trial)
    observed[0] = vectors[0]
    observed[0, 1, 0, 0] = np.nextafter(np.float32(24.), np.float32(25.))
    prefix.confirm(trial)
    assert trial.events["qualified_prefix_frames"] == 1
