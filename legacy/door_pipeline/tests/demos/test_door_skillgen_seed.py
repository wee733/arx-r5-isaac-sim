# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""Tests for converting approved door attempts into SkillGen seeds."""

import json

import numpy as np
import pytest

from helpers import PHASES, LinearKinematics, make_attempt
from arx_door.demos.seed import (
    ENV_ID,
    build_skillgen_arrays,
    load_seed,
    write_skillgen_hdf5,
)


def test_unapproved_attempt_cannot_become_a_skillgen_seed(tmp_path):
    """Removing approval must stop data from entering source generation."""
    attempt = make_attempt(tmp_path / 'attempt', approved=False)

    with pytest.raises(ValueError, match='user-approved'):
        load_seed(attempt)


def test_seed_maps_to_two_non_overlapping_macro_skills(tmp_path):
    """Changing macro endpoints must not insert planning inside contact."""
    attempt = make_attempt(tmp_path / 'attempt')

    arrays = build_skillgen_arrays(load_seed(attempt), LinearKinematics())

    assert arrays.macro_boundaries == {
        'knob_interaction': (1, 7),
        'edge_interaction': (8, 12),
    }
    assert arrays.eef_pose['link6'].shape == (12, 4, 4)
    assert arrays.target_eef_pose['link6'].shape == (12, 4, 4)
    np.testing.assert_allclose(arrays.eef_pose['link6'][0, :3, 3], [1, 2, 3])
    np.testing.assert_allclose(arrays.target_eef_pose['link6'][1, :3, 3], [1, 2.02, 3])
    np.testing.assert_array_equal(
        arrays.subtask_start_signals['knob_interaction'].reshape(-1),
        [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    )
    np.testing.assert_array_equal(
        arrays.subtask_term_signals['knob_interaction'].reshape(-1),
        [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
    )
    np.testing.assert_array_equal(
        arrays.subtask_start_signals['edge_interaction'].reshape(-1),
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
    )
    assert arrays.phase_names == tuple(PHASES.tolist())


def test_hdf5_matches_isaac_lab_mimic_layout(tmp_path):
    """Renaming nested datagen fields must break the loader-facing contract."""
    h5py = pytest.importorskip('h5py')
    attempt = make_attempt(tmp_path / 'attempt')
    arrays = build_skillgen_arrays(load_seed(attempt), LinearKinematics())
    output = tmp_path / 'seed.hdf5'

    write_skillgen_hdf5(arrays, output, env_name=ENV_ID)

    with h5py.File(output) as dataset:
        assert json.loads(dataset['data'].attrs['env_args'])['env_name'] == ENV_ID
        demo = dataset['data/demo_0']
        assert demo.attrs['num_samples'] == 12
        assert demo.attrs['success']
        np.testing.assert_allclose(demo['actions'][:], arrays.actions)
        assert demo['obs/datagen_info/eef_pose/link6'].shape == (12, 4, 4)
        assert demo['obs/datagen_info/object_pose/knob'].shape == (12, 4, 4)
        assert demo['obs/datagen_info/subtask_start_signals/edge_interaction'].shape == (12, 1)
        assert demo['obs/diagnostics/phase_id'].shape == (12,)
