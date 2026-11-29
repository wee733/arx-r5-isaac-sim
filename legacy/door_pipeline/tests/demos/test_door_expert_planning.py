# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""The expert's collision request uses observed fingers, including name order."""

import io
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from helpers import load_script


collector = load_script('demos/collect_door_upright.py', 'door_expert_collector')


def test_native_request_uses_measured_fingers_and_named_arm_coordinates():
    # Real A02 open-finger snapshot values; scrambled names prevent a silent
    # assumption that the articulation's DOF order matches the URDF order.
    state = {'joint_names': ['joint8', 'joint3', 'joint1', 'joint7',
                             'joint2', 'joint6', 'joint4', 'joint5'],
             'joints': [.0439998098, .3, .1, .0439998768, .2, .6, .4, .5],
             'gripper_command': 0}
    request = collector.native_plan_request(state, np.zeros(6), [])
    assert request['start_positions'] == [.1, .2, .3, .4, .5, .6]
    assert request['gripper_joint_positions'] == [.0439998768, .0439998098]
    assert request['gripper_state_source'] == 'measured_joint_state'
    state['joint_names'][0] = 'joint7'
    with pytest.raises(ValueError, match='uniquely named'):
        collector.native_plan_request(state, np.zeros(6), [])


def unlock_state(angle_deg, latch_m, finger_force_n=(20.49, 49.41)):
    forces = np.zeros((2, 2, 3))
    forces[:, 0, 0] = finger_force_n
    return {'door_joints': [0, np.deg2rad(angle_deg), latch_m],
            'finger_contact_forces': forces.tolist()}


@pytest.mark.parametrize('feedback, expected_angles, succeeds', [
    # Even if45deg has already unlocked, keep the original47deg confirmation.
    ([unlock_state(44, .0156), unlock_state(44.5, .0158)], [45, 47], True),
    # Actual freshE002 final feedback: both required measurements were short.
    ([unlock_state(41.0344, .0145946), unlock_state(42.5340, .0151278),
      unlock_state(44, .0156)], [45, 47, 49], True),
    # Actual freshK002 final feedback: latch passes, angle does not.
    ([unlock_state(42.7473, .0152037), unlock_state(43.31494, .0154053),
      unlock_state(43.6, .0155)], [45, 47, 49], True),
    # Angle alone also cannot stop recovery;51 must satisfy both measurements.
    ([unlock_state(42, .0148), unlock_state(44, .015),
      unlock_state(44.5, .0153), unlock_state(44.7, .0156)],
     [45, 47, 49, 51], True),
    ([unlock_state(42, .015), unlock_state(43, .0154),
      unlock_state(43.49, .0156), unlock_state(43.495, .01561)],
     [45, 47, 49, 51], False),
    ([unlock_state(42, .015), unlock_state(44, .0151),
      unlock_state(44.5, .0152), unlock_state(44.9, .0153)],
     [45, 47, 49, 51], False),
    # A historical peak or successful command flag must not override feedback.
    ([unlock_state(44.1255, .0157),
      {**unlock_state(43.31494, .0154053), 'peak_handle_deg': 44.1255, 'success': True},
      unlock_state(43.3, .0154), unlock_state(43.3, .0154)],
     [45, 47], False),
])
def test_bounded_unlock_requires_both_current_measurements_and_stops_early(
        feedback, expected_angles, succeeds):
    grasp = np.eye(4)
    grasp[:3, :3] = Rotation.from_euler('z', 90, degrees=True).as_matrix()
    grasp[:3, 3] = [.313, -.5202, .928]
    original = grasp.copy()
    commands, contacts = [], []
    feedback_index = 0
    def pose(target, phase, grip, duration):
        nonlocal feedback_index
        angle = -Rotation.from_matrix(grasp[:3, :3].T @ target[:3, :3]).as_euler(
            'xyz', degrees=True)[0]
        commands.append((float(angle), phase, grip, duration, target.copy()))
        assert duration != .2, 'same-target pose confirmation would unload the grasp'
        state = feedback[feedback_index]
        feedback_index += 1
        return state
    def contact(state, body_index):
        assert body_index == 0
        assert np.min(np.linalg.norm(np.asarray(state['finger_contact_forces'])[:, 0], axis=1)) >= 3
        contacts.append(state)
    audit = {}
    if succeeds:
        state, target = collector.unlock_knob_with_feedback(grasp, pose, contact, audit=audit)
        assert state is feedback[-1]
        np.testing.assert_array_equal(target, commands[-1][-1])
    else:
        with pytest.raises(RuntimeError, match='bounded recovery to 51|recovery stopped'):
            collector.unlock_knob_with_feedback(grasp, pose, contact, audit=audit)
    assert [entry[0] for entry in commands] == pytest.approx(expected_angles)
    assert [entry[3] for entry in commands] == [3] + [.8] * (len(commands) - 1)
    assert audit['confirmation_tool_angles_deg'] == []
    assert audit['attempted_tool_angles_deg'] == expected_angles
    assert audit['stopped_tool_angle_deg'] == expected_angles[-1]
    assert audit['success'] == succeeds
    assert all(entry[1:3] == ('unlock_round_knob', 0) for entry in commands)
    assert len(contacts) == len(commands)
    for command in commands:
        np.testing.assert_array_equal(command[-1][:3, 3], original[:3, 3])
    np.testing.assert_array_equal(grasp, original)


@pytest.mark.parametrize('confirmed_at', [47, 49, 51])
def test_post_command_unlock_returns_final_pose_without_an_extra_motion(confirmed_at):
    main_angles = []
    audit = {}
    def pose(target, phase, grip, duration):
        angle = round(-Rotation.from_matrix(target[:3, :3]).as_euler('xyz', degrees=True)[0])
        assert duration in (3, .8), 'do not replan a supposed dwell from measured joints'
        main_angles.append(angle)
        return unlock_state(44, .0156) if angle == confirmed_at else unlock_state(
            41 + (angle - 45) * .4, .014 + (angle - 45) * .0002)
    state, target = collector.unlock_knob_with_feedback(
        np.eye(4), pose, lambda state, body: None, audit=audit)
    assert collector.measured_knob_unlocked(state)
    assert -Rotation.from_matrix(target[:3, :3]).as_euler('xyz', degrees=True)[0] == pytest.approx(confirmed_at)
    assert main_angles == [angle for angle in [45, 47, 49, 51] if angle <= confirmed_at]
    assert audit['confirmation_tool_angles_deg'] == []
    assert audit['success'] and audit['stopped_tool_angle_deg'] == confirmed_at
    assert audit['stop_reason'] == 'unlocked_by_post_command_feedback'


@pytest.mark.parametrize('feedback', [
    # Real fresh03 E002: contacts persisted while49deg lost transmitted torque.
    [unlock_state(41.03439, .014594601), unlock_state(42.534043, .015127829),
     unlock_state(42.165220, .014996666)],
    # Real fresh03 K002: a much larger regression at49deg, still with both contacts.
    [unlock_state(42.747302, .015203728), unlock_state(43.314942, .015405292),
     unlock_state(39.319610, .013984587)],
    [unlock_state(41, .0145), unlock_state(42, .015), unlock_state(42, .0151)],
    [unlock_state(41, .0145), unlock_state(42, .015), unlock_state(42.2, .015)],
    [unlock_state(41, .0145), unlock_state(42, .015), unlock_state(42.2, .0149)],
])
def test_recovery_stall_or_regression_with_contacts_refuses_51_degree_command(feedback):
    commands, audit = [], {}
    def pose(target, *unused):
        angle = round(-Rotation.from_matrix(target[:3, :3]).as_euler('xyz', degrees=True)[0])
        commands.append(angle)
        return feedback[len(commands) - 1]
    with pytest.raises(RuntimeError, match='stopped at 49 degrees'):
        collector.unlock_knob_with_feedback(np.eye(4), pose, lambda state, body: None, audit=audit)
    assert commands == [45, 47, 49]
    assert not audit['success'] and audit['stop_reason'] == 'recovery_no_measured_progress'


@pytest.mark.parametrize('final', [unlock_state(41, .015), unlock_state(42, .0145)])
def test_original_sequence_without_both_positive_measurements_refuses_recovery(final):
    commands, audit = [], {}
    feedback = [unlock_state(41, .0145), final]
    def pose(target, *unused):
        commands.append(target.copy())
        return feedback[len(commands) - 1]
    with pytest.raises(RuntimeError, match='normal 45/47 sequence'):
        collector.unlock_knob_with_feedback(np.eye(4), pose, lambda state, body: None, audit=audit)
    assert audit['attempted_tool_angles_deg'] == [45, 47]
    assert audit['stop_reason'] == 'normal_sequence_no_measured_progress'


@pytest.mark.parametrize('lost_at', [45, 47, 49, 51])
def test_bounded_unlock_contact_loss_stops_before_another_command(lost_at):
    commands = []
    def pose(target, *unused):
        angle = round(-Rotation.from_matrix(target[:3, :3]).as_euler('xyz', degrees=True)[0])
        commands.append(angle)
        return unlock_state(42 + (angle - 45) * .2, .014 + (angle - 45) * .0001,
                            (2, 40) if angle == lost_at else (20, 40))
    def contact(state, body_index):
        assert body_index == 0
        if np.min(np.linalg.norm(np.asarray(state['finger_contact_forces'])[:, 0], axis=1)) < 3:
            raise RuntimeError('both fingers must maintain the intended object contact')
    with pytest.raises(RuntimeError, match='both fingers'):
        collector.unlock_knob_with_feedback(np.eye(4), pose, contact)
    assert commands == [angle for angle in [45, 47, 49, 51] if angle <= lost_at]


@pytest.mark.parametrize('joints', [[0, np.nan, .016], [0, .8], [0, .8, np.inf]])
def test_invalid_unlock_measurement_cannot_request_extra_motion(joints):
    with pytest.raises(ValueError, match='finite measured door joints'):
        collector.measured_knob_unlocked({'door_joints': joints})


@pytest.mark.parametrize('command_continuity', [False, True])
def test_unlock_continuity_is_opt_in_only_for_second_and_recovery_commands(command_continuity):
    requests = []
    feedback = [unlock_state(41, .014), unlock_state(42, .0145),
                unlock_state(43, .015), unlock_state(44, .0156)]
    def pose(target, phase, grip, duration, **kwargs):
        requests.append(kwargs)
        return feedback[len(requests) - 1]
    audit = {}
    collector.unlock_knob_with_feedback(np.eye(4), pose, lambda state, body: None,
                                        audit=audit, command_continuity=command_continuity)
    assert requests[0] == {}
    assert requests[1:] == ([{'interpolation_start': 'previous_commanded'}] * 3
                            if command_continuity else [{}] * 3)
    assert audit['attempted_tool_angles_deg'] == [45, 47, 49, 51]
    assert audit['command_continuity_enabled'] is command_continuity


@pytest.mark.parametrize('command_continuity', [False, True])
@pytest.mark.parametrize('lose_knob_contact', [False, True])
def test_knob_family_keeps_the_grasp_and_checks_real_door_following(
        tmp_path, monkeypatch, lose_knob_contact, command_continuity):
    output = tmp_path / 'session'
    output.mkdir()
    urdf = tmp_path / 'robot.urdf'
    class Kinematics:
        def __init__(self, unused):
            pass
        def ik(self, goal, start):
            return np.asarray(start)
    monkeypatch.setattr(collector, 'ArmKinematics', Kinematics)
    monkeypatch.setattr(collector, 'planning_urdf', lambda unused: urdf)
    monkeypatch.setattr(collector, 'runtime_provenance', lambda: {})
    monkeypatch.setattr(collector, 'validate_runtime', lambda unused: 'cpu_test')
    monkeypatch.setattr(collector, 'usd_environment', lambda: {})
    state = {
        'ok': True, 'joint_names': [f'joint{i}' for i in range(1, 9)],
        'joints': [0] * 6 + [.028, .028], 'door_joints': [0, 0, 0],
        'world_to_base': np.eye(4).tolist(), 'panel': np.eye(4).tolist(),
        'knob': np.eye(4).tolist(), 'link6': np.eye(4).tolist(),
        'images': {'wrist': str(output / 'frame.png')},
        'camera_panel_clearance_m': .1, 'arm_contact_forces': [[0, 0, 0]] * 6,
        'finger_contact_forces': [[[4, 0, 0], [0, 0, 0]]] * 2,
        'urdf_path': str(urdf), 'runtime_profile': 'cpu_test',
    }
    state['knob'][0][3] = .2
    state['knob'][2][3] = 1
    commands = []
    def response(request, **unused):
        command = json.loads(request.data)
        commands.append(command)
        if command['op'] == 'pose':
            rotation = Rotation.from_quat(command['quaternion_xyzw']).as_matrix()
            pose = np.eye(4)
            pose[:3, :3] = rotation
            pose[:3, 3] = command['position']
            state['link6'] = pose.tolist()
            if command['phase'] == 'unlock_round_knob':
                state['door_joints'][1:] = [np.deg2rad(45), .016]
            if command['phase'] in ('pull_knob_for_gap', 'pull_door_by_knob'):
                # Project the commanded tool X orientation onto the door hinge;
                # this fixture follows the actual target transform, not a list
                # of assumed pull angles.
                angle = np.pi / 2 - np.arctan2(rotation[1, 0], rotation[0, 0])
                state['door_joints'][0] = angle
                panel = np.eye(4)
                panel[:3, :3] = Rotation.from_euler('z', -angle).as_matrix()
                state['panel'] = panel.tolist()
                if lose_knob_contact and command['phase'] == 'pull_door_by_knob':
                    state['finger_contact_forces'] = np.zeros((2, 2, 3)).tolist()
        return io.BytesIO(json.dumps(state).encode())
    monkeypatch.setattr(collector.urllib.request, 'urlopen', response)
    def native(command, **unused):
        destination = Path(command[command.index('--output') + 1])
        if '--scene' in command:
            destination.write_text(json.dumps({'cuboids': []}))
        else:
            request = json.loads(Path(command[command.index('--request') + 1]).read_text())
            assert request['gripper_joint_positions'] == [.028, .028]
            assert request['gripper_state_source'] == 'measured_joint_state'
            destination.write_text(json.dumps({'positions': [[0] * 6, [0] * 6],
                                               'timestamps': [0, 1]}))
    monkeypatch.setattr(collector.subprocess, 'run', native)
    argv = ['collect_door_upright.py', '--session-output', str(output),
            '--name', 'knob_test', '--behavior-family', 'knob_hold_open', '--final-angle', '33']
    if command_continuity:
        argv.append('--unlock-command-continuity')
    monkeypatch.setattr(sys, 'argv', argv)
    if lose_knob_contact:
        with pytest.raises(RuntimeError, match='both fingers'):
            collector.main()
    else:
        collector.main()
        assert np.rad2deg(state['door_joints'][0]) == pytest.approx(33)
    assert commands[-1]['op'] == 'end'
    assert commands[-1]['success'] == (not lose_knob_contact)
    assert commands[-1]['expert_parameters']['behavior_family'] == 'knob_hold_open'
    parameters = commands[-1]['expert_parameters']
    manifest = json.loads((output / 'knob_test_commands/command_manifest.json').read_text())
    assert parameters['unlock_tool_command_cap_deg'] == manifest['unlock_tool_command_cap_deg'] == 51
    assert parameters['unlock_feedback_policy'] == manifest['unlock_feedback_policy']
    assert parameters['unlock_feedback_policy']['success_feedback'] == 'post_command_measured_handle_and_latch'
    assert parameters['unlock_feedback_policy']['additional_confirmation_motion'] is False
    assert parameters['unlock_feedback_policy']['recovery_status'] == 'experimental_not_physically_validated'
    assert parameters['unlock_command_continuity'] is command_continuity
    assert manifest['unlock_command_continuity'] is command_continuity
    assert parameters['unlock_feedback_policy']['command_continuity']['enabled'] is command_continuity
    unlock_commands = [command for command in commands if command.get('phase') == 'unlock_round_knob']
    assert [command['duration'] for command in unlock_commands] == [3, .8]
    assert unlock_commands[0].get('interpolation_start', 'measured') == 'measured'
    assert unlock_commands[1].get('interpolation_start', 'measured') == (
        'previous_commanded' if command_continuity else 'measured')
    assert all('interpolation_start' not in command for command in commands
               if command.get('phase') != 'unlock_round_knob')
    assert parameters['unlock_feedback_outcome'] == manifest['unlock_feedback_outcome']
    assert parameters['unlock_feedback_outcome']['attempted_tool_angles_deg'] == [45, 47]
    assert parameters['unlock_feedback_outcome']['stopped_tool_angle_deg'] == 47
    assert parameters['unlock_feedback_outcome']['success']
    phases = [command.get('phase') for command in commands]
    assert 'pull_door_by_knob' in phases
    assert not set(phases).intersection({'release_knob', 'retreat_from_knob',
                                        'cumotion_transfer_to_upright_edge', 'grasp_door_edge'})
