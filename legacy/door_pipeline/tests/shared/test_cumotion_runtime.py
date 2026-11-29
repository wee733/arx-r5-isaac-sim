# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0
"""Protect migration isolation and native planner artifact handling."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from helpers import ROOT, load_script


def worker_module():
    module = load_script('planner/door_cumotion_worker.py', 'door_cumotion_worker')
    return module


def test_explicit_missing_model_does_not_fall_back_to_another_robot(tmp_path, monkeypatch):
    # The environment variable is no longer a selector; only the CLI override is.
    monkeypatch.setenv('ARX_DESCRIPTION_DIR', str(tmp_path / 'ignored'))
    with pytest.raises(FileNotFoundError, match='missing'):
        worker_module().resolve_description_dir(tmp_path / 'missing')


def test_description_defaults_to_project_assets_and_cli_override(tmp_path):
    package = tmp_path / 'model'
    (package / 'urdf').mkdir(parents=True)
    (package / 'xrdf').mkdir()
    (package / 'urdf/r5a_cumotion.urdf').touch()
    (package / 'xrdf/r5a.xrdf').touch()
    worker = worker_module()
    assert worker.resolve_description_dir() == (Path(__file__).resolve().parents[2] / 'assets/arx_r5a')
    assert worker.resolve_description_dir(package) == package


def test_launcher_clears_both_isaac_python_and_native_library_paths(tmp_path):
    fake_python = tmp_path / 'python'
    fake_python.write_text('#!/usr/bin/env bash\n'
                           'printf "%s\\n" "${PYTHONPATH-unset}" "${PYTHONHOME-unset}" '
                           '"${LD_LIBRARY_PATH-unset}" "${PYTHONNOUSERSITE-unset}" "$1"\n')
    fake_python.chmod(0o755)
    environment = {
        **os.environ,
        'CUMOTION_PYTHON': str(fake_python),
        'PYTHONPATH': '/sim51/python',
        'PYTHONHOME': '/sim51',
        'LD_LIBRARY_PATH': '/sim61/native_libraries',
    }
    environment.pop('CUMOTION_RUNTIME_DIR', None)
    result = subprocess.run([str(ROOT / 'scripts/door/planner/run_cumotion.sh')],
                            env=environment, capture_output=True, text=True, check=True)
    assert result.stdout.splitlines() == ['', 'unset', 'unset', '1', '-s']


GRIPPER_URDF = '''<robot name="fixture">
  <joint name="joint7" type="prismatic"><limit lower="0" upper="0.044" /></joint>
  <joint name="joint8" type="prismatic"><limit lower="0" upper="0.044" />
    <mimic joint="joint7" /></joint></robot>'''
GRIPPER_XRDF = 'default_joint_positions:\n  joint1: 0.0\ncspace:\n  joint_names: [joint1]\n'


def test_native_gripper_uses_measured_auxiliary_joint_and_preserves_mimic():
    request = {'gripper_joint_positions': [.044000005, .044],
               'gripper_state_source': 'measured_joint_state'}
    xrdf, provenance = worker_module().configure_gripper_defaults(GRIPPER_XRDF, GRIPPER_URDF, request)
    assert '  joint7: 0.044\n' in xrdf
    assert 'joint8:' not in xrdf
    assert provenance['measured_joint_positions_m'] == request['gripper_joint_positions']
    assert provenance['native_joint_positions_m'] == [.044, .044]
    assert provenance['boundary_noise_clipped']
    assert provenance['source'] == 'measured_joint_state'


@pytest.mark.parametrize('positions', [[.05, .05], [.044, .04], [float('nan'), 0], [0]])
def test_native_gripper_rejects_unrepresentable_measured_states(positions):
    with pytest.raises(ValueError):
        worker_module().configure_gripper_defaults(GRIPPER_XRDF, GRIPPER_URDF, {
            'gripper_joint_positions': positions, 'gripper_state_source': 'measured_joint_state'})


def test_missing_saved_gripper_state_is_explicitly_legacy():
    xrdf, provenance = worker_module().configure_gripper_defaults(GRIPPER_XRDF, GRIPPER_URDF, {})
    assert xrdf == GRIPPER_XRDF
    assert provenance['source'] == 'legacy_xrdf_default'
    assert provenance['state_supplied'] is False


def test_direct_path_is_minimum_jerk_with_bounded_peak_velocity():
    module = worker_module()
    start, target = np.zeros(6), np.array([0.8, -0.4, 0.2, 0.0, 0.1, 0.0])
    times, positions = module.direct_joint_path(start, target, peak_velocity=0.4, sample_dt=1 / 30)
    np.testing.assert_allclose(positions[0], start)
    np.testing.assert_allclose(positions[-1], target)
    assert times[-1] == pytest.approx(15 / 8 * 0.8 / 0.4)
    velocity = np.abs(np.diff(positions, axis=0)) / np.diff(times)[:, None]
    assert velocity.max() <= 0.4 + 1e-3
    # Straight in joint space: every sample lies on the start-target segment.
    fraction = positions[:, 0] / 0.8
    np.testing.assert_allclose(positions, fraction[:, None] * target, atol=1e-12)


def test_direct_path_check_reports_the_first_blocking_reason():
    module = worker_module()
    start, target = np.zeros(6), np.full(6, 0.1)

    def check(within_limits=lambda q: True, self_colliding=lambda q: False,
              obstacle_distance=lambda q: 0.2):
        return module.check_direct_path(start, target, clearance=0.015, within_limits=within_limits,
                                        self_colliding=self_colliding,
                                        obstacle_distance=obstacle_distance)

    assert check() == (True, pytest.approx(0.2), None)
    clear, minimum, reason = check(obstacle_distance=lambda q: 0.05 - q[0])
    assert not clear and minimum < 0.015 and 'clearance' in reason
    clear, _, reason = check(within_limits=lambda q: q[0] < 0.05)
    assert not clear and 'joint limits' in reason
    clear, _, reason = check(self_colliding=lambda q: q[0] > 0.09)
    assert not clear and 'self collision' in reason
