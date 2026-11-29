"""Pure host checks of the new AutoData profile, without starting Isaac Sim."""

from types import SimpleNamespace

import numpy as np
import pytest

from door_stack.sim.acceptance import (
    RuntimeAcceptance,
    acceptance_state,
    domain_success,
    reset_acceptance,
)


def step(state, env_ids=None, *, angle=0, handle=0, latch=0, force=3,
         opposed=True, arm=2, clearance=.01):
    env_ids = list(range(state.num_envs)) if env_ids is None else env_ids
    count = len(env_ids)
    contacts = np.zeros((count, 2, 2, 3))
    contacts[:, 0, :, 1] = force
    contacts[:, 1, :, 1] = -force if opposed else force
    arms = np.zeros((count, 2, 3))
    arms[:, 0, 0] = arm
    state.update(env_ids, np.tile([np.deg2rad(angle), np.deg2rad(handle), latch], (count, 1)),
                 contacts, arms, np.full((count, 1), clearance))


def complete(state, env_ids=None, **final):
    step(state, env_ids)
    step(state, env_ids, handle=43.5, latch=.0154)
    step(state, env_ids, angle=10, handle=43.5, latch=.0154)
    step(state, env_ids, angle=30, handle=43.5, latch=.0154, **final)


def test_profile_accepts_exact_inclusive_force_and_clearance_boundaries():
    state = RuntimeAcceptance(2)
    complete(state)
    assert state.accepted().tolist() == [True, True]
    summary = state.summary(0)
    assert summary['frames'] == 4
    assert summary['max_arm_contact_n'] == 2
    assert summary['min_camera_clearance_m'] == .01
    assert summary['grasp_unlock_gap_ordered']
    assert summary['knob_hold_contact_fraction'] == 1
    assert summary['thresholds']['max_arm_contact_n'] == 2


@pytest.mark.parametrize('angle,accepted', [(29, False), (29.000001, True)])
def test_final_angle_is_strictly_above_29_degrees(angle, accepted):
    state = RuntimeAcceptance(1)
    complete(state)
    step(state, angle=angle, handle=43.5, latch=.0154)
    assert bool(state.accepted()[0]) is accepted


@pytest.mark.parametrize('bad', [dict(arm=2.00001), dict(clearance=.009999),
                                 dict(arm=np.nan), dict(clearance=np.nan)])
def test_whole_episode_violation_survives_later_good_steps(bad):
    state = RuntimeAcceptance(1)
    step(state, force=0, **bad)
    complete(state)
    assert not state.accepted()[0]
    assert state.summary(0)['reasons']


def test_first_physical_gap_starts_hold_check_even_without_grasp():
    state = RuntimeAcceptance(1)
    step(state)
    step(state, handle=43.5, latch=.0154)
    step(state, angle=10, handle=43.5, latch=.0154, force=0)
    step(state, angle=10, handle=43.5, latch=.0154)
    step(state, angle=30, handle=43.5, latch=.0154)
    assert not state.accepted()[0]
    summary = state.summary(0)
    assert summary['knob_hold_start_frame'] == 2
    assert summary['knob_hold_first_loss_frame'] == 2


def test_success_followed_by_loss_and_retouch_remains_rejected():
    state = RuntimeAcceptance(1)
    complete(state)
    assert state.accepted()[0]
    step(state, angle=30, force=2.999)
    step(state, angle=30)
    assert not state.accepted()[0]
    assert state.summary(0)['knob_hold_first_loss_frame'] == 4


def test_final_forces_must_be_opposed_even_with_enough_magnitude():
    state = RuntimeAcceptance(1)
    complete(state, opposed=False)
    assert not state.accepted()[0]
    assert 'final_grip' in state.summary(0)['reasons']


@pytest.mark.parametrize('event', ['missing_unlock', 'unlock_before_grasp', 'simultaneous'])
def test_grasp_unlock_gap_events_need_strict_order(event):
    state = RuntimeAcceptance(1)
    if event == 'missing_unlock':
        step(state)
        step(state, angle=10)
    elif event == 'unlock_before_grasp':
        step(state, force=0, handle=43.5, latch=.0154)
        step(state, handle=43.5, latch=.0154)
        step(state, angle=10, handle=43.5, latch=.0154)
    else:
        step(state, angle=10, handle=43.5, latch=.0154)
    step(state, angle=30, handle=43.5, latch=.0154)
    assert not state.accepted()[0]


def test_partial_reset_does_not_change_another_episode():
    state = RuntimeAcceptance(2)
    complete(state)
    state.reset([1])
    assert state.accepted().tolist() == [True, False]
    assert state.summary(0)['frames'] == 4
    assert state.summary(1)['frames'] == 0
    complete(state, [1])
    assert state.accepted().tolist() == [True, True]
    assert [item['env_id'] for item in state.summaries([1, 0])] == [1, 0]


def test_domain_success_reports_live_acceptance_per_env():
    env = fake_scene_env()
    state = acceptance_state(env)
    assert state is acceptance_state(env)
    assert domain_success(env).tolist() == [False, False]
    complete(state)
    assert domain_success(env).tolist() == [True, True]
    # A later violation is irreversible within the episode.
    step(state, [0], angle=20)
    assert domain_success(env).tolist() == [False, True]
    reset_acceptance(env, [0])
    assert state.summary(0)['frames'] == 0
    assert state.summary(1)['frames'] == 4


def test_edge_grip_requires_opposing_panel_normal_components():
    state = RuntimeAcceptance(1, behavior_family='edge_regrasp')
    complete(state, force=3)
    # A 3 N world-Y force at 30 deg has only 2.598 N on the panel normal.
    assert not state.accepted()[0]
    step(state, angle=30, force=4)
    assert state.accepted()[0]


def test_non_finite_contact_cannot_be_hidden_by_a_later_valid_grip():
    state = RuntimeAcceptance(1)
    step(state, force=np.nan)
    complete(state)
    assert not state.accepted()[0]


def test_bad_batch_shape_does_not_partially_update_state():
    state = RuntimeAcceptance(2)
    with pytest.raises(ValueError, match='door_joint_pos'):
        state.update([0, 1], np.zeros((1, 3)), np.zeros((2, 2, 2, 3)),
                     np.zeros((2, 1, 3)), np.ones((2, 1)))
    assert [s['frames'] for s in state.summaries()] == [0, 0]


def test_pre_action_safety_violation_is_not_lost_in_good_post_step():
    state = RuntimeAcceptance(1)
    state.observe_safety([0], np.array([[[2.001, 0, 0]]]), np.array([[.01]]))
    complete(state)
    assert not state.accepted()[0]


class FakeAsset:
    def __init__(self, joints, bodies, positions, body_positions):
        self.joints, self.bodies = joints, bodies
        self.data = SimpleNamespace(joint_pos=np.asarray(positions, float),
                                    body_link_state_w=np.asarray(body_positions, float))

    def find_joints(self, names, preserve_order):
        return [self.joints.index(name) for name in names], names

    def find_bodies(self, names, preserve_order):
        return [self.bodies.index(name) for name in names], names


def fake_scene_env():
    robot_pose = np.zeros((2, 1, 13))
    robot_pose[:, 0, 0] = [1, 4]
    robot_pose[:, 0, 6] = 1  # pinned Lab 3 quaternion order: XYZW
    panel_pose = robot_pose.copy()
    panel_pose[:, 0, 0] -= 1
    robot = FakeAsset([f'joint{i}' for i in range(1, 8)], ['link6'],
                      np.arange(14).reshape(2, 7), robot_pose)
    robot.actuators = SimpleNamespace(target_command=SimpleNamespace(position=np.zeros((2, 7))))
    door = FakeAsset(['hinge_joint', 'handle_joint', 'latch_joint'], ['door_panel'],
                     np.zeros((2, 3)), panel_pose)
    sensor_data = SimpleNamespace(normal_force_matrix_w=np.zeros((2, 1, 2, 3)))
    camera_data = SimpleNamespace(pos_w=robot_pose[:, 0, :3].copy(),
                                  quat_w_opengl=robot_pose[:, 0, 3:7].copy(),
                                  output={'rgb': np.stack([np.full((2, 3, 3), i, np.uint8) for i in (11, 22)])})
    prim_paths = [SimpleNamespace(GetPath=lambda i=i: f'/World/envs/env_{i}/robot/link6/camera')
                  for i in range(2)]
    camera = SimpleNamespace(data=camera_data, frame=np.zeros(2, dtype=np.int64),
                             _sensor_prims=prim_paths)
    def set_world_poses(positions, orientations, convention):
        assert convention == 'opengl'
        camera.data.pos_w = np.asarray(positions).copy()
        camera.data.quat_w_opengl = np.asarray(orientations).copy()
    camera.set_world_poses = set_world_poses
    def update(*args, **kwargs):
        camera.frame += 1
    camera.update = update
    ego = SimpleNamespace(frame=np.zeros(2, dtype=np.int64),
                          data=SimpleNamespace(output={'rgb': camera_data.output['rgb'] + 1}))
    def update_ego(*args, **kwargs):
        ego.frame += 1
    ego.update = update_ego
    class Scene(dict):
        pass
    scene = Scene(robot=robot, door=door)
    scene.env_prim_paths = [f"/World/envs/env_{i}" for i in range(2)]
    scene.sensors = {
        'wrist_camera': camera, 'ego_camera': ego, 'left_panel_contact': SimpleNamespace(data=sensor_data),
        'right_panel_contact': SimpleNamespace(data=sensor_data),
        'arm_contacts': SimpleNamespace(data=SimpleNamespace(net_normal_forces_w=np.zeros((2, 6, 3)))),
    }
    env = SimpleNamespace(num_envs=2, step_dt=1/30, scene=scene, device='cpu',
                          active_episode_mask=np.ones(2, bool), cfg=SimpleNamespace(behavior_family='knob_hold_open',
                          asset_bindings={
                              'robot': {'bodies': {'end_effector': robot.bodies[0]},
                                        'joints': {'arm': robot.joints[:6], 'fingers': robot.joints[6:]}},
                              'door': {'bodies': {'panel': door.bodies[0]},
                                       'joints': dict(zip(('hinge', 'actuator', 'latch'), door.joints)),
                                       'semantics': {'panel_box': {'center_m': [.3795, .0228, .915],
                                                                   'half_size_m': [.3625, .019, .395]}}}},
                          arx_wrist_mount=np.eye(4), decimation=4), sim=SimpleNamespace(render=lambda: None),
                          obs_buf={'policy': {'extra': np.ones((2, 1)), 'joint_pos': np.zeros((2, 7))}})
    from door_stack.sim.recorders import initialize_recording
    initialize_recording(env, None)
    return env


def test_pre_action_camera_and_state_rows_follow_each_environment():
    from door_stack.sim.recorders import capture_pre_step
    env = fake_scene_env()
    key, obs = capture_pre_step(env)
    assert key == 'obs'
    assert obs['joint_pos'].tolist() == np.arange(14).reshape(2, 7).tolist()
    assert obs['wrist_rgb'][:, 0, 0, 0].tolist() == [11, 22]
    assert obs['extra'].tolist() == [[1], [1]]
    assert obs['ego_rgb'][:, 0, 0, 0].tolist() == [12, 23]
    np.testing.assert_array_equal(env._arx_pre_action_camera['wrist_camera_pose'],
                                  env._arx_pre_action_camera['wrist_camera_expected_pose'])
    assert env._arx_pre_action_camera['camera_frame_id'].tolist() == [[1], [1]]


def test_post_step_records_physics_and_updates_shared_acceptance():
    from door_stack.sim.recorders import (
        capture_pre_step, capture_post_step, capture_joint_target_substep, reset_recording,
    )
    env = fake_scene_env()
    capture_pre_step(env)
    for substep in range(4):
        env.scene['robot'].actuators.target_command.position[:] = substep
        capture_joint_target_substep(env)
    key, diagnostics = capture_post_step(env)
    assert key == 'obs/diagnostics'
    assert diagnostics['door_joint_pos'].shape == (2, 3)
    assert diagnostics['finger_contacts'].shape == (2, 2, 2, 3)
    assert diagnostics['wrist_camera_pose'].shape == (2, 4, 4)
    np.testing.assert_array_equal(diagnostics['joint_target_substeps'][0, :, 0], np.arange(4))
    assert acceptance_state(env).summary(0)['frames'] == 1
    reset_recording(env, [1])
    assert acceptance_state(env).summary(0)['frames'] == 1
    assert acceptance_state(env).summary(1)['frames'] == 0
    assert env._arx_last_camera_frame.tolist() == [1, -1]
    env.active_episode_mask[:] = [False, True]
    capture_pre_step(env)
    assert env._arx_camera_steps.tolist() == [1, 1]
    assert env._arx_last_camera_frame.tolist() == [1, 2]


def test_camera_sync_rejects_one_wrong_environment_pose():
    from door_stack.sim.recorders import capture_pre_step
    env = fake_scene_env()
    def stale_pose(*args, **kwargs):
        env.scene.sensors['wrist_camera'].data.pos_w[1] = [0, 0, 0]
    env.scene.sensors['wrist_camera'].set_world_poses = stale_pose
    with pytest.raises(RuntimeError, match='env 1'):
        capture_pre_step(env)


def test_camera_prim_rows_cannot_be_permuted():
    from door_stack.sim.recorders import capture_pre_step
    env = fake_scene_env()
    env.scene.sensors["wrist_camera"]._sensor_prims.reverse()
    with pytest.raises(RuntimeError, match="row 0 belongs to /World/envs/env_1"):
        capture_pre_step(env)


def test_post_step_without_pre_action_camera_evidence_fails_closed():
    from door_stack.sim.recorders import capture_post_step
    with pytest.raises(RuntimeError, match='pre-action'):
        capture_post_step(fake_scene_env())


def test_capture_protocol_requires_a_fresh_per_environment_frame_counter():
    from door_stack.sim.recorders import capture_pre_step
    env = fake_scene_env()
    env.scene.sensors['wrist_camera'].update = lambda *args, **kwargs: None
    with pytest.raises(RuntimeError, match='frame did not advance'):
        capture_pre_step(env)


def test_capture_protocol_rejects_an_unavailable_camera_frame_counter():
    from door_stack.sim.recorders import capture_pre_step
    env = fake_scene_env()
    env.scene.sensors['wrist_camera'].data.frame = np.zeros(2, dtype=int)
    del env.scene.sensors['wrist_camera'].frame
    env.scene.sensors['wrist_camera'].update = lambda *args, **kwargs: None
    with pytest.raises(AttributeError, match='frame'):
        capture_pre_step(env)


def test_one_substep_grip_loss_after_transient_gap_rejects_later_retouch():
    state = RuntimeAcceptance(1)
    step(state)
    step(state, handle=43.5, latch=.0154)
    for tick, angle, left in ((1, 9.9, 0), (2, 10, 3), (3, 9.9, 2.999), (4, 10.1, 3)):
        state.observe_knob_tick(0, tick, np.deg2rad(angle), [left, 3])
    step(state, angle=10.1)
    step(state, angle=30)
    summary = state.summary(0)
    assert not summary["accepted"]
    assert summary["knob_hold_120hz"] == {"samples": 4, "first_gap_tick": 2, "first_loss_tick": 3}
    assert summary["knob_hold_first_loss_frame"] == 2
    assert summary["knob_hold_contact_fraction"] == .5
    assert summary["knob_hold_min_finger_force_n"] == [2.999, 3]
    state.reset([0])
    assert state.summary(0)["knob_hold_120hz"] == {"samples": 0, "first_gap_tick": None, "first_loss_tick": None}


@pytest.mark.parametrize("tick,angle,force", [(2, 10., [3., 3.]), (1, float("nan"), [3., 3.]),
                                             (1, 10., [float("nan"), 3.]), (1, 10., [-1., 3.])])
def test_rejects_missing_physics_ticks_and_nonfinite_hinge_or_finger_force(tick, angle, force):
    state = RuntimeAcceptance(1)
    with pytest.raises(ValueError, match="120 Hz"):
        state.observe_knob_tick(0, tick, angle, force)


def test_transient_preopening_slip_does_not_reject_a_valid_120hz_hold():
    state = RuntimeAcceptance(1)
    # Ordered grasp, unlock and gap on successive action frames.
    for frame, angle in enumerate((0, 0, 10, 30)):
        for index in range(4):
            fingers = [0., 3.] if frame == 1 and index == 1 else [3., 3.]
            state.observe_knob_tick(0, 4 * frame + index + 1, np.deg2rad(angle), fingers)
        step(state, angle=angle, handle=43.5 if frame else 0, latch=.0154 if frame else 0)
    assert state.accepted()[0]
    assert state.summary(0)["knob_hold_120hz"] == {"samples": 16, "first_gap_tick": 9, "first_loss_tick": None}

@pytest.mark.parametrize("missing", ["ego_camera", "policy", "asset_bindings", "active_episode_mask", "sensor_prims"])
def test_required_capture_inputs_fail_before_acceptance_advances(missing):
    from door_stack.sim.recorders import capture_pre_step
    env = fake_scene_env()
    if missing == "ego_camera":
        del env.scene.sensors["ego_camera"]
    elif missing == "policy":
        del env.obs_buf["policy"]
    elif missing == "asset_bindings":
        del env.cfg.asset_bindings
    elif missing == "active_episode_mask":
        del env.active_episode_mask
    else:
        env.scene.sensors["wrist_camera"]._sensor_prims.clear()
    with pytest.raises((AttributeError, KeyError, RuntimeError), match=missing if missing != "sensor_prims" else "distinct"):
        capture_pre_step(env)
    assert env._arx_camera_steps.tolist() == [0, 0]
    assert env._arx_pre_action_camera is None


def test_stale_ego_and_missing_actuator_samples_fail_without_committing_a_row():
    from door_stack.sim.recorders import capture_post_step, capture_pre_step
    env = fake_scene_env()
    env.scene.sensors["ego_camera"].update = lambda *args, **kwargs: None
    with pytest.raises(RuntimeError, match="same capture tick"):
        capture_pre_step(env)
    assert env._arx_camera_steps.tolist() == [0, 0]
    env = fake_scene_env()
    capture_pre_step(env)
    with pytest.raises(RuntimeError, match="4 actuator samples"):
        capture_post_step(env)
    assert acceptance_state(env).frames.tolist() == [0, 0]


def test_missing_behavior_family_fails_at_startup():
    from door_stack.sim.recorders import initialize_recording
    env = fake_scene_env()
    del env.cfg.behavior_family
    with pytest.raises(AttributeError, match="behavior_family"):
        initialize_recording(env, None)
