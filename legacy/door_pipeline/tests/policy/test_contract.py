# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0
"""Protect the 6-radian + 1-metre hardware-facing policy boundary."""

import numpy as np
import pytest

from arx_door.policy.contract import action_chunk, observation


def test_rgb_state_and_language_keep_training_axes_and_units():
    rgb = np.full((480, 640, 3), [9, 31, 247], dtype=np.uint8)
    state = np.array([.1, .2, .3, .4, .5, .6, .028], dtype=np.float32)
    obs = observation(rgb, state, 'Open the door.')
    assert obs['video']['wrist'].shape == (1, 1, 480, 640, 3)
    assert obs['video']['wrist'][0, 0, 0, 0].tolist() == [9, 31, 247]
    np.testing.assert_array_equal(obs['state']['single_arm'][0, 0], state[:6])
    assert obs['state']['gripper'][0, 0, 0] == np.float32(.028)
    assert obs['language']['annotation.human.task_description'] == [['Open the door.']]


def test_decoded_actions_are_absolute_and_preserve_joint_order():
    values = np.tile(np.array([.1, .2, .3, .4, .5, .6, .028], np.float32), (16, 1))
    reply = {'single_arm': values[None, :, :6], 'gripper': values[None, :, 6:]}
    chunk = action_chunk(reply)
    np.testing.assert_array_equal(chunk, values)


@pytest.mark.parametrize('bad', ['nan', 'wrong_horizon', 'wrong_gripper_unit'])
def test_invalid_action_reply_is_rejected_before_execution(bad):
    reply = {'single_arm': np.zeros((1, 16, 6), np.float32),
             'gripper': np.full((1, 16, 1), .028, np.float32)}
    if bad == 'nan':
        reply['single_arm'][0, 3, 2] = np.nan
    elif bad == 'wrong_horizon':
        reply['single_arm'] = reply['single_arm'][:, :8]
    else:
        reply['gripper'][:] = 28.0
    with pytest.raises(ValueError):
        action_chunk(reply)
