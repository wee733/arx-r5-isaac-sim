from types import SimpleNamespace

import numpy as np
import pytest

from door_stack.contracts.takeover import OPEN_M, trigger, unlock_margin
from door_stack.teacher.feedback_expert import FeedbackExpert
from door_stack.teacher.sim_dagger import LearnedApproach, centered_command


@pytest.mark.parametrize("offset", [(0, 0, -.04), (0, 0, .04), (0, -.04, 0), (0, .04, 0), (-.04, .03, -.02)])
def test_detects_real_offset_and_corrects_in_measured_direction(offset):
    trace = np.zeros((1, 9))
    trace[0, :3] = offset
    trace[0, 3] = .02
    assert trigger(trace, 30) == "premature_close"
    tool, goal = np.eye(4), np.eye(4)
    tool[:3, 3] = offset
    correction = centered_command(tool, goal)[:3, 3] - offset
    assert correction @ -tool[:3, 3] > 0


def test_measured_stall_and_loaded_rebound_require_the_correct_contact_history():
    rows = np.zeros((16, 9))
    rows[:, 3] = OPEN_M
    rows[:, 8] = OPEN_M
    rows[:, 2] = np.linspace(.08, .04, len(rows))
    assert trigger(rows, 30) is None
    rows[:, 2] = .04
    assert trigger(rows, 30) == "stalled_alignment"
    rows[:, :3] = 0.
    rows[:, 8] = 0.
    assert trigger(rows[:14], 30) is None
    assert trigger(rows, 30) == "missed_grip"
    rows[:, 4] = 4.
    rows[:, 6] = np.deg2rad(38)
    assert trigger(rows, 30) == "stalled_loaded_twist"
    rows[-1, 6] = np.deg2rad(36.8)
    assert trigger(rows, 30) == "handle_rebound"
    rows[-2, 4] = 0.
    assert trigger(rows, 30) is None
    rows[-1, 5] = np.deg2rad(.25)
    assert trigger(rows, 30) == "pull_before_secure_unlock"
    rows[-1, 5] = np.deg2rad(10.)
    assert trigger(rows, 30) is None


def test_wire_rejects_continuous_or_nonfinite_grip_without_disguising_it_as_a_class():
    rpc = SimpleNamespace(infer=lambda *args: np.array([[0., 0., 0., 0., 0., 0., .032]], np.float32))
    actor = LearnedApproach(rpc, SimpleNamespace(replan_steps=1))
    rgb = np.zeros((2, 2, 3), np.uint8)
    with pytest.raises(ValueError, match="binary"):
        actor(0., np.zeros(13, np.float32), rgb, rgb)
    rpc.infer = lambda *args: np.array([[0., 0., 0., 0., 0., 0., np.nan]], np.float32)
    with pytest.raises(ValueError, match="binary"):
        actor(0., np.zeros(13, np.float32), rgb, rgb)


def test_measured_unlock_margin_requires_angle_latch_and_nine_continuous_frames():
    class Hold:
        def __init__(self, rebound):
            self.door = np.array([0., np.deg2rad(44.7), .0158])
            self.joints = []
            self.rebound = rebound
            self.frame_finger_forces = np.full((4, 2), 4.)
            self.strict = SimpleNamespace(gap_tick=[-1])

        def step(self, action, label, phase):
            assert phase == "loaded_unlock" and action[7] == 0
            np.testing.assert_array_equal(action, label)
            ticks = np.tile(self.door, (4, 1))
            if self.rebound and len(self.joints) == 4:
                ticks[1, 1] = np.deg2rad(44.)
            self.joints.append(ticks)

    assert not unlock_margin(np.array([0., np.deg2rad(44.2), .016]))
    assert not unlock_margin(np.array([0., np.deg2rad(45.), .0155]))
    for rebound in (False, True):
        recorder = Hold(rebound)
        teacher = SimpleNamespace(hz=30, record=recorder)
        assert FeedbackExpert.settled_unlock(teacher, np.eye(4), "loaded_unlock") is not rebound
        assert len(recorder.joints) == (5 if rebound else 9)


def test_physical_reset_offset_is_expressed_in_station_axes_before_images_or_physics(monkeypatch):
    import sys
    from scipy.spatial.transform import Rotation
    from door_stack.sim import fixed
    from door_stack.contracts.takeover import training_door_offset

    robot = dict(position=[.2, .1, .6], quaternion_xyzw=Rotation.from_euler("z", 90, degrees=True).as_quat().tolist())
    door = dict(position=[1., 2., .2], quaternion_xyzw=[0, 0, 0, 1])
    spec = {"assets": {"door": {"initial_pose": door}, "robot": {"initial_pose": robot}}}
    monkeypatch.setattr(fixed, "prepare_stage", lambda: None)
    monkeypatch.setattr(fixed, "assemble_workcell", lambda *args: spec)
    monkeypatch.setitem(sys.modules, "door_stack.sim.env_door", SimpleNamespace(build=lambda resolved, *a, **kw: resolved))
    monkeypatch.setattr(fixed, "open_workcell", lambda resolved, seed, cameras: resolved["assets"]["door"]["initial_pose"])
    source = [0, -.012, -3.5]
    bounds = [[-.025, .025], [-.025, .025], [-4, 4]]
    delta = training_door_offset([0, -.02, .025], source, bounds)
    startup = fixed.build_fixed(None, None, SimpleNamespace(policy_hz=30), 123, source, door_offset=delta)
    np.testing.assert_allclose(startup["position"], [1.02, 2., .225])
    with pytest.raises(ValueError, match="outside training"):
        training_door_offset([0., .02, 0.], source, bounds)
    for invalid in ([0, .046, 0], [np.nan, 0, 0], [0, 0]):
        with pytest.raises(ValueError, match="finite XYZ"):
            training_door_offset(invalid, source, bounds)


@pytest.mark.parametrize("corruption", [None, "wire", "reset", "dwell", "reason", "labels", "window", "historic"])
def test_independent_online_audit_detects_broken_switch_wire_or_substep(corruption, tmp_path):
    import hashlib
    import h5py
    from door_stack.contracts.pose_codec import decode
    from door_stack.data.takeover import verify_online

    n = 12
    phases = np.repeat([0, 1, 2, 3], [n, 10, 1, 2])
    count = len(phases)
    names = ["policy_control", "loaded_unlock", "loaded_pull", "loaded_hold"]
    wire = np.zeros((count, 7), np.float32)
    labels = phases != 0
    recovery = phases == 1
    state = np.zeros((count, 13), np.float32)
    force = np.ones((count, 4, 2), np.float32) * 3.1
    door = np.zeros((count, 4, 3), np.float32)
    door[n:, :, 1] = np.deg2rad(44.6)
    door[n:, :, 2] = .0158
    post = np.c_[np.zeros((n, 3)), state[1:n+1, 6], force[:n, -1].min(1), door[:n, -1], wire[:n, 6]]
    reason = "stalled_loaded_twist"
    switch = dict(frame=n, checkpoint="fixed-policy", reason=reason, offset_mount_xyz_m=[0, 0, 0],
                  rpc_requests=[dict(timestamp_s=i / 30, state_sha256=hashlib.sha256(state[i]).hexdigest()) for i in (0, 8)])
    original = dict(events=dict(takeover=switch, policy_failure=dict(reason=reason)))
    replay = dict(events=dict(policy_failure=dict(reason=reason), door_reset=dict(door_offset_station_xyz_m=[0, 0, 0],
                  nominal_door_root_world_m=[0, 0, 0], nominal_station_quaternion_xyzw=[0, 0, 0, 1], door_root_world_m=[0, 0, 0])))
    with h5py.File(tmp_path / "example.h5", "w") as f:
        ep = f.create_group("episode")
        ep.attrs.update(station_offset=[0., 0., 0.], disturbance_m=0., policy_checkpoint="fixed-policy")
        ep["online/wire_action"] = wire
        if corruption != "historic":
            ep["online"].attrs["open_stall_s"] = 1.5
            for receipt in (original, replay):
                receipt["events"]["policy_failure"].update(first_frame=n-1, open_stall_s=1.5)
        ep["policy/frame"] = np.arange(n)
        ep["policy/raw_action"] = wire[:n]
        ep["policy/post_observation"] = post
        ep["executed_action"] = decode(wire)
        ep["expert_recovery_action"] = decode(wire)
        ep["obs_pre/state"] = state
        ep["obs_pre/grasp_target_mount"] = np.tile(np.eye(4), (count, 1, 1))
        ep["obs_pre/object_pose_mount"] = np.tile(np.eye(4), (count, 1, 1))
        ep["post_physics/door_joint_pos"] = door
        ep["post_physics/knob_contact_n"] = force
        if corruption == "wire":
            wire[-1, 6] = .032
        elif corruption == "reset":
            ep["obs_pre/object_pose_mount"][0, 2, 3] = -.025
        elif corruption == "reason":
            switch["reason"] = "handle_rebound"
        elif corruption == "dwell":
            door[n + 6, 1, 2] = .01555
        elif corruption == "window":
            replay["events"]["policy_failure"]["open_stall_s"] = .5
        elif corruption == "labels":
            labels[2] = True
        args = (ep, wire, names, phases, labels, recovery, original, replay, dict(door_joint_pos=door, online_post_observation=post),
                30, dict(origin_world_m=[0, 0, 0], origin_yaw_deg=0.))
        if corruption not in (None, "historic"):
            with pytest.raises((AssertionError, ValueError)):
                verify_online(*args)
        else:
            assert verify_online(*args)["reason"] == reason



def test_open_stall_window_changes_only_unloaded_stationary_open_approach():
    from door_stack.contracts.takeover import open_stall_seconds, recorded_open_stall
    for invalid in (0., 1., 1.4999, True, "1.5", np.nan, np.inf):
        with pytest.raises(ValueError, match="0.5 or 1.5"):
            open_stall_seconds(invalid)
    assert recorded_open_stall(SimpleNamespace(attrs={})) == .5
    rows = np.zeros((46, 9))
    rows[:, 2] = .07
    rows[:, 3] = OPEN_M
    rows[:, 8] = OPEN_M
    assert trigger(rows[:15], 30, open_stall_s=.5) == "stalled_alignment"
    assert trigger(rows[:44], 30, open_stall_s=1.5) is None
    assert trigger(rows[:45], 30, open_stall_s=1.5) == "stalled_alignment"
    # The long window cannot take over if alignment recently resumed.
    rows[-15:, 2] = np.linspace(.09, .07, 15)
    assert trigger(rows, 30, open_stall_s=1.5) is None
    rows[:, 8] = 0
    assert trigger(rows[:1], 30, open_stall_s=1.5) == "premature_close"
    rows[:, :3] = 0
    assert trigger(rows[:15], 30, open_stall_s=1.5) == "missed_grip"
    rows[:, 4] = 5.
    assert trigger(rows[:12], 30, open_stall_s=1.5) == "stalled_loaded_twist"


def test_independent_batch_replay_rejects_a_different_registered_stall_window(tmp_path):
    import json
    import h5py
    from door_stack.teacher.batch import run_batch

    source = "fixed_train_0000"
    dest = tmp_path / source
    dest.mkdir()
    with h5py.File(dest / "episode.h5", "w") as f:
        ep = f.create_group("episode")
        ep.attrs.update(source_id=source, split="training", disturbance_m=0., condition="B", reset_seed=2)
        ep.create_group("online").attrs["open_stall_s"] = 1.5
    (dest / "result.json").write_text(json.dumps(dict(passed=True)))
    stations = tmp_path / "stations.json"
    stations.write_text(json.dumps(dict(stations=dict(training=[dict(source=source, offset=[0., 0., 0.])]))))
    args = SimpleNamespace(batch_phase="replay", batch_root=tmp_path, stations=stations, physics_only=True,
                           condition="B", qualified_source=None, control_gate=None)
    with pytest.raises(ValueError, match="stall window differs"):
        run_batch(args, specs=[dict(source_id=source, seed=2, disturbance_m=0., open_stall_s=.5)])
