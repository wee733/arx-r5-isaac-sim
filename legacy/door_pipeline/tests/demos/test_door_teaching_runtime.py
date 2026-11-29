# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""CPU coverage of the expert recorder's force-buffer validity boundary."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from arx_door.kinematics import ArmKinematics
from arx_door.runtime import arx_description_dir
from helpers import load_script


TEACHING = load_script('demos/door_teach_session.py', 'door_teach_session')


def test_filtered_contact_read_preserves_force_units_and_layout():
    forces = np.zeros((2, 2, 3))
    forces[0, 1, 1] = 4
    calls = []

    def read(dt):
        calls.append(dt)
        return forces

    result = TEACHING.contact_forces(
        SimpleNamespace(get_contact_force_matrix=read), (2, 2, 3), filtered=True,
    )
    assert result is forces
    assert calls == [1 / 120]


@pytest.mark.parametrize('values', [None, np.zeros((1, 6, 3)), np.full((6, 3), np.nan)])
def test_missing_changed_or_nonfinite_contact_buffer_is_rejected(values):
    view = SimpleNamespace(get_net_contact_forces=lambda dt: values)
    with pytest.raises(RuntimeError, match='Core contact'):
        TEACHING.contact_forces(view, (6, 3))


def test_preloop_failure_closes_sim61_with_failure_exit(monkeypatch, tmp_path):
    """An initialization error must survive Kit's fast shutdown exit behavior."""
    closed = []
    app = SimpleNamespace(close=lambda **kwargs: closed.append(kwargs))
    monkeypatch.setitem(sys.modules, 'isaacsim', SimpleNamespace(SimulationApp=lambda settings: app))
    monkeypatch.setattr(TEACHING, 'runtime_provenance', lambda: {})
    monkeypatch.setattr(TEACHING, 'validate_runtime', lambda runtime: 'isaac61')
    monkeypatch.setattr(TEACHING, 'simulation_environment', lambda: os.environ.copy())
    urdf = tmp_path / 'robot.urdf'
    urdf.write_text('<robot/>')
    monkeypatch.setattr(TEACHING, 'planning_urdf', lambda explicit: urdf)
    monkeypatch.setattr(sys, 'argv', ['door_teach_session.py', '--scene', str(tmp_path / 'scene.usd'),
                                     '--output', str(tmp_path / 'session'), '--urdf', str(urdf)])

    def fail(*args):
        raise RuntimeError('camera initialization failed')

    monkeypatch.setattr(TEACHING, 'run_session', fail)
    with pytest.raises(RuntimeError, match='camera initialization failed'):
        TEACHING.main()
    assert closed == [{'exit_code': 1}]


def real_unlock_boundary():
    # Actual51 r.65/+30 after45, frames772/773/796. No simulator or saved
    # dataset is required: use the selected real ARX URDF and recorded joints.
    kin = ArmKinematics(arx_description_dir() / 'urdf/r5a_cumotion.urdf')
    commanded = np.array([.16783154010772705, 2.2403407096862793, 1.950579285621643,
                          .28976526856422424, .6914361119270325, -.7854114174842834])
    measured = np.array([.16701440513134003, 2.239806652069092, 1.949052333831787,
                         .28515830636024475, .6969888806343079, -.7638776898384094])
    target = commanded.copy()
    target[5] = -.8203179836273193
    return kin, commanded, measured, kin.fk(target)


def test_real_45_to_47_continuation_preserves_command_and_removes_initial_unload():
    kin, commanded, measured, goal = real_unlock_boundary()
    cache = TEACHING.CartesianCommandCache()
    cache.complete_pose(kin.fk(commanded), commanded, 'world')
    default = TEACHING.plan_cartesian_command(kin, measured, goal, .8, command_cache=cache)
    continuation = TEACHING.plan_cartesian_command(
        kin, measured, goal, .8, interpolation_start='previous_commanded', command_cache=cache)
    np.testing.assert_array_equal(default[0], measured)
    np.testing.assert_array_equal(continuation[0], commanded)
    # Check the actual 120Hz first arm command, rather than a cached pose alone.
    times = np.linspace(0, 1, len(continuation))
    first = np.array([np.interp(1/96, times, continuation[:, j]) for j in range(6)])
    first_default = np.array([np.interp(1/96, times, default[:, j]) for j in range(6)])
    ref = kin.fk(commanded)[:3, :3]
    roll = lambda q: -Rotation.from_matrix(ref.T @ kin.fk(q)[:3, :3]).as_rotvec()[0]
    assert roll(first) > 0, 'the next first command must advance the previous45deg goal'
    assert roll(first_default) < np.deg2rad(-.5), 'measured default preserves the observed unloading'
    assert all(roll(q) >= -1e-6 for q in continuation)
    assert np.max(np.abs(np.diff(continuation, axis=0))) * 23/.8 <= .6
    explicit_default = TEACHING.plan_cartesian_command(
        kin, measured, goal, .8, interpolation_start='measured', command_cache=cache)
    np.testing.assert_array_equal(default, explicit_default)


@pytest.mark.parametrize('operation', ['joints', 'hold', 'trajectory', 'reset', 'begin', 'end', 'shutdown'])
def test_intervening_arm_or_episode_operations_invalidate_continuation(operation):
    cache = TEACHING.CartesianCommandCache()
    cache.complete_pose(np.eye(4), np.zeros(6), 'world')
    cache.before_operation(operation)
    with pytest.raises(ValueError, match='successful prior pose in the same frame'):
        cache.previous_commanded('world')


def test_missing_cross_frame_or_failed_pose_cache_is_rejected_before_motion():
    kin, commanded, measured, goal = real_unlock_boundary()
    cache = TEACHING.CartesianCommandCache()
    with pytest.raises(ValueError, match='successful prior pose'):
        TEACHING.plan_cartesian_command(
            kin, measured, goal, .8, interpolation_start='previous_commanded', command_cache=cache)
    cache.complete_pose(kin.fk(commanded), commanded, 'world')
    cache.before_operation('snapshot')
    cache.before_operation('observe')
    np.testing.assert_array_equal(cache.previous_commanded('world')[1], commanded)
    with pytest.raises(ValueError, match='same frame'):
        TEACHING.plan_cartesian_command(
            kin, measured, goal, .8, frame='base',
            interpolation_start='previous_commanded', command_cache=cache)
    assert cache.goal is None
    cache.complete_pose(kin.fk(commanded), commanded, 'world')
    unreachable = goal.copy()
    unreachable[0, 3] = 10
    with pytest.raises(ValueError, match='IK failed'):
        TEACHING.plan_cartesian_command(
            kin, measured, unreachable, .8,
            interpolation_start='previous_commanded', command_cache=cache)
    with pytest.raises(ValueError, match='successful prior pose'):
        cache.previous_commanded('world')
