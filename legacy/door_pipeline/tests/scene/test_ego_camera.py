# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0
"""Body-fixed ego camera pose and intrinsics."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from arx_door.scene.ego_camera import ego_mount, ego_world_pose, focal_length_mm


def test_mount_follows_the_robot_placement_and_pitches_up():
    placement = {'position': [1.0, 2.0, 0.5],
                 'quaternion_xyzw': Rotation.from_euler('z', 90, degrees=True).as_quat().tolist()}
    mount = ego_mount({'position_base_m': [0.1, 0.0, 0.12], 'pitch_up_deg': 20.0})
    position, quaternion = ego_world_pose(placement, mount)
    np.testing.assert_allclose(position, [1.0, 2.1, 0.62], atol=1e-12)
    forward = Rotation.from_quat(quaternion).apply([1, 0, 0])
    # Base +X points along world +Y; the camera looks 20 degrees above it.
    np.testing.assert_allclose(forward, [0, math.cos(math.radians(20)), math.sin(math.radians(20))],
                               atol=1e-12)


def test_focal_length_reproduces_the_field_of_view():
    focal = focal_length_mm(87.0)
    assert 2 * math.degrees(math.atan(20.955 / (2 * focal))) == pytest.approx(87.0)


def test_invalid_mounts_are_rejected():
    with pytest.raises(ValueError):
        ego_mount({'horizontal_fov_deg': 180})
    with pytest.raises(ValueError):
        ego_mount({'position_base_m': [0, 0]})
