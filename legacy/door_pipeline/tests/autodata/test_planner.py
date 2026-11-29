# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed, pinned cuRobo converter; run inside AutoData Docker."""
from pathlib import Path

import pytest
import yaml

from door_stack.autodata_plugin import planner


def test_robot_geometry_is_excluded_but_door_geometry_is_not():
    robot = '/World/envs/env_0/R5a/link7/visuals/mesh'
    door = '/World/envs/env_0/Door/door_handle/visuals/mesh'
    assert any(part in robot for part in planner.WORLD_IGNORE)
    assert not any(part in door for part in planner.WORLD_IGNORE)


def test_actual_curobo_xrdf_conversion(tmp_path):
    pytest.importorskip('curobo.util.xrdf_utils')
    config = yaml.safe_load(planner.robot_config_file(tmp_path).read_text())['robot_cfg']['kinematics']
    assert config['ee_link'] == 'link6'
    assert Path(config['urdf_path']).is_file()
    assert config['collision_spheres']
    # cuRobo expands the URDF joints, then locks the finger excluded by XRDF.
    active = [joint for joint in config['cspace']['joint_names']
              if joint not in config['lock_joints']]
    assert active == [f'joint{i}' for i in range(1, 7)]
    assert config['lock_joints'] == {'joint7': 0.0}
