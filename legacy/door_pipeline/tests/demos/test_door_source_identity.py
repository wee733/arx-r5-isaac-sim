# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""Source/HDF5 input binding rejects content substitution before Kit loads."""

import hashlib
import json
import sys

import h5py
import pytest

from arx_door.demos.seed import (
    KNOB_HOLD_PHASE_ORDER, build_skillgen_arrays, load_seed, write_skillgen_hdf5,
)
from arx_door.demos.source_identity import bind_seed_hdf5
from helpers import LinearKinematics, load_script, make_attempt


@pytest.fixture
def source_pair(tmp_path):
    source = make_attempt(tmp_path / 'attempt')
    output = tmp_path / 'seed.hdf5'
    write_skillgen_hdf5(build_skillgen_arrays(load_seed(source), LinearKinematics()), output)
    return source, output


def test_migrated_approved_seed_binds_actual_content_once(source_pair, monkeypatch):
    source, output = source_pair
    with h5py.File(output, 'a') as file:
        demo = file['data/demo_0']
        demo.attrs['source_path'] = '/home/workspace/old-machine/candidate_006'
        del demo.attrs['source_quality_status']
        del demo.attrs['behavior_family']
        del demo.attrs['final_contact_object']
        del file['data'].attrs['behavior_family']
    original_hash = hashlib.sha256
    calls = []
    def counting_hash(value):
        calls.append(len(value))
        return original_hash(value)
    monkeypatch.setattr(hashlib, 'sha256', counting_hash)
    identity = bind_seed_hdf5(source, output, LinearKinematics())
    assert identity['quality_status'] == 'user_approved_seed'
    assert identity['behavior_family'] == 'edge_regrasp'
    assert identity['content_verified'] and identity['derived_poses_verified']
    assert identity['source_path_matches_current_location'] is False
    assert calls == [(source / 'trajectory.npz').stat().st_size]


@pytest.mark.parametrize('field', [
    'actions', 'obs/diagnostics/joint_state', 'obs/diagnostics/timestamp',
    'obs/diagnostics/door_joint_pos', 'obs/diagnostics/finger_contacts',
    'obs/diagnostics/camera_clearance', 'obs/diagnostics/arm_contacts',
    'obs/diagnostics/phase_id', 'obs/datagen_info/eef_pose/link6',
    'obs/datagen_info/target_eef_pose/link6', 'obs/datagen_info/object_pose/knob',
    'obs/datagen_info/object_pose/panel',
    'obs/datagen_info/subtask_start_signals/knob_interaction',
    'obs/datagen_info/subtask_term_signals/edge_interaction',
])
def test_forged_provenance_does_not_hide_changed_numeric_data(source_pair, field):
    source, output = source_pair
    with h5py.File(output, 'a') as file:
        dataset = file[f'data/demo_0/{field}']
        first = (0,) * dataset.ndim
        dataset[first] += 1
    with pytest.raises(ValueError, match='does not match the reviewed NPZ'):
        bind_seed_hdf5(source, output, LinearKinematics())


@pytest.mark.parametrize('attribute,value', [
    ('source_sha256', 'unrelated-source'), ('source_quality_status', 'agent_reviewed_seed'),
    ('num_samples', 11), ('macro_boundaries', '{}'),
    ('behavior_family', 'knob_hold_open'), ('final_contact_object', 'knob'),
])
def test_conflicting_contract_or_approval_is_rejected(source_pair, attribute, value):
    source, output = source_pair
    with h5py.File(output, 'a') as file:
        file['data/demo_0'].attrs[attribute] = value
    with pytest.raises(ValueError, match='input HDF5'):
        bind_seed_hdf5(source, output, LinearKinematics())


@pytest.mark.parametrize('change', ['second_demo', 'missing_diagnostics', 'phase_names', 'env'])
def test_incomplete_or_ambiguous_dataset_cannot_bind(source_pair, change):
    source, output = source_pair
    with h5py.File(output, 'a') as file:
        if change == 'second_demo':
            file['data'].create_group('demo_1')
        elif change == 'missing_diagnostics':
            del file['data/demo_0/obs/diagnostics']
        elif change == 'phase_names':
            file['data/demo_0/obs/diagnostics'].attrs['phase_names'] = '[]'
        else:
            file['data'].attrs['env_args'] = json.dumps({'env_name': 'other-scene'})
    with pytest.raises(ValueError, match='input HDF5'):
        bind_seed_hdf5(source, output, LinearKinematics())


@pytest.mark.parametrize('field', ['position', 'quaternion_xyzw', 'handle_world_xyz'])
def test_unchanged_npz_does_not_hide_changed_world_placement(source_pair, field):
    source, output = source_pair
    metadata = json.loads((source / 'episode.json').read_text())
    scene = metadata['scene_placement']
    if field == 'position':
        scene['placement'][field][0] += .01
    elif field == 'quaternion_xyzw':
        scene['placement'][field] = [0, 0, 1, 0]
    else:
        scene[field][0] += .01
    (source / 'episode.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='does not match the reviewed NPZ'):
        bind_seed_hdf5(source, output, LinearKinematics())


def test_knob_family_uses_its_single_macro_contract(source_pair):
    import numpy as np
    source, output = source_pair
    metadata = json.loads((source / 'episode.json').read_text())
    metadata['expert_parameters'] = {'behavior_family': 'knob_hold_open'}
    with np.load(source / 'trajectory.npz') as archive:
        values = {key: archive[key][:len(KNOB_HOLD_PHASE_ORDER)] for key in archive.files}
    values['phase'] = np.asarray(KNOB_HOLD_PHASE_ORDER)
    metadata['frames'] = len(KNOB_HOLD_PHASE_ORDER)
    np.savez_compressed(source / 'trajectory.npz', **values)
    (source / 'episode.json').write_text(json.dumps(metadata))
    write_skillgen_hdf5(build_skillgen_arrays(load_seed(source), LinearKinematics()), output)
    identity = bind_seed_hdf5(source, output, LinearKinematics())
    assert identity['behavior_family'] == 'knob_hold_open'
    assert identity['final_contact_object'] == 'knob'
    with h5py.File(output, 'a') as file:
        del file['data/demo_0'].attrs['behavior_family']
    with pytest.raises(ValueError, match='behavior family'):
        bind_seed_hdf5(source, output, LinearKinematics())
