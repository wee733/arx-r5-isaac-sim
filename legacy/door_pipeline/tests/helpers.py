# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""Reusable test helpers: repository paths, CLI script loading and small fixtures."""

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOOR_SCRIPTS = ROOT / 'scripts/door'
FIXTURES = Path(__file__).resolve().parent / 'fixtures'


def load_script(relative, name=None):
    """Import a CLI under ``scripts/door`` without running its ``__main__`` block."""
    path = DOOR_SCRIPTS / relative
    spec = importlib.util.spec_from_file_location(name or path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LinearKinematics:
    """Map the first three joints to a link6 translation with identity rotation."""

    def fk(self, joints):
        result = np.eye(4)
        result[:3, 3] = np.asarray(joints)[:3]
        return result

    def ik(self, target, seed):
        """Retain the seed branch while solving the translational fixture."""
        result = np.asarray(seed).copy()
        result[:3] = target[:3, 3]
        return result


PHASES = np.asarray([
    'cumotion_approach_knob',
    'approach_knob',
    'grasp_knob',
    'unlock_round_knob',
    'pull_knob_for_gap',
    'release_knob',
    'retreat_from_knob',
    'cumotion_transfer_to_upright_edge',
    'approach_door_edge',
    'grasp_door_edge',
    'pull_door_by_edge',
    'hold_door_open',
])


def make_attempt(path, *, approved=True):
    """Write one complete, compact teaching attempt fixture."""
    path.mkdir()
    count = len(PHASES)
    state = np.zeros((count, 7), dtype=np.float32)
    action = np.zeros((count, 7), dtype=np.float64)
    state[:, 0] = np.arange(count, dtype=np.float32) / 100
    action[:, 1] = np.arange(count, dtype=np.float64) / 50
    state[:, 6] = 0.028
    action[:, 6] = 0.028
    door = np.zeros((count, 3), dtype=np.float32)
    door[:, 0] = np.linspace(0, np.deg2rad(30), count)
    np.savez_compressed(
        path / 'trajectory.npz',
        state=state,
        action=action,
        timestamp=np.arange(count) / 30,
        phase=PHASES,
        door=door,
        contacts=np.zeros((count, 2, 2, 3), dtype=np.float32),
        camera_clearance=np.full(count, 0.1),
        arm_contacts=np.zeros((count, 6, 3), dtype=np.float32),
    )
    metadata = {
        'schema': 'arx-door-teaching-attempt-v1',
        'success': True,
        'quality_status': 'user_approved_seed' if approved else 'pending',
        'frames': count,
        'fps': 30,
        'scene_placement': {
            'seed': 7,
            'handle_world_xyz': [0.313, -0.3752, 0.928],
            'placement': {
                'position': [1.0, 2.0, 3.0],
                'quaternion_xyzw': [0.0, 0.0, 0.0, 1.0],
                'angle_deg': 0.0,
            },
        },
    }
    (path / 'episode.json').write_text(json.dumps(metadata))
    return path
