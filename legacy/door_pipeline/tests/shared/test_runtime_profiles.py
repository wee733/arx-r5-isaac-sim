# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""Prevent source release, ABI and dependency drift before Kit starts."""

import json
from types import SimpleNamespace

import pytest

from arx_door import runtime
from arx_door.runtime import PROFILE_PATH, validate_runtime


@pytest.mark.parametrize('profile_name', ('isaac51', 'isaac61'))
def test_pinned_profiles_and_abi_drift(profile_name):
    """Subpackage versions cannot disguise incompatible Python or source."""
    expected = json.loads(PROFILE_PATH.read_text())['profiles'][profile_name]
    actual = {**expected, 'python': expected['python'] + '.14', 'isaac_lab_package': '24.2.4'}
    assert validate_runtime(actual) == profile_name
    with pytest.raises(RuntimeError, match='unvalidated local changes'):
        validate_runtime({**actual, 'isaac_lab_source_changes': [' M source/isaaclab/math.py']})
    for key, value in (('python', '3.10.1'), ('numpy', '2.5.1'),
                       ('isaac_lab_revision', 'unvalidated-source'), ('torch', '2.6.0')):
        with pytest.raises(RuntimeError, match=key):
            validate_runtime({**actual, key: value})


def test_unknown_sim_release_is_not_guessed_compatible():
    """An untested minor Sim update requires an explicit new profile."""
    with pytest.raises(RuntimeError, match='Unsupported Isaac Sim'):
        validate_runtime({'isaac_sim': '6.2.0.0'})


def test_explicit_lab_root_cannot_misreport_loaded_source(tmp_path, monkeypatch):
    actual = tmp_path / 'actual'
    source = actual / 'source/isaaclab/isaaclab/__init__.py'
    source.parent.mkdir(parents=True)
    source.touch()
    (actual / 'VERSION').write_text('3.0.0')
    monkeypatch.setattr(runtime.importlib.util, 'find_spec',
                        lambda name: SimpleNamespace(origin=str(source)))
    monkeypatch.setenv('ISAAC_LAB_ROOT', str(actual))
    assert runtime.isaac_lab_root() == actual
    monkeypatch.setenv('ISAAC_LAB_ROOT', str(tmp_path / 'stale'))
    with pytest.raises(RuntimeError, match='differs from the loaded'):
        runtime.isaac_lab_root()


def test_cartesian_ik_and_native_planner_cannot_use_different_robots(tmp_path, monkeypatch):
    description = tmp_path / 'description'
    urdf = description / 'urdf/r5a_cumotion.urdf'
    urdf.parent.mkdir(parents=True)
    urdf.touch()
    xrdf = description / 'xrdf/r5a.xrdf'
    xrdf.parent.mkdir()
    xrdf.touch()
    monkeypatch.setattr(runtime, 'arx_description_dir', lambda: description)
    assert runtime.planning_urdf(urdf) == urdf
    other = tmp_path / 'other.urdf'
    other.touch()
    with pytest.raises(RuntimeError, match='differs from the native'):
        runtime.planning_urdf(other)
    xrdf.unlink()
    with pytest.raises(RuntimeError, match='XRDF not found'):
        runtime.planning_urdf(urdf)
