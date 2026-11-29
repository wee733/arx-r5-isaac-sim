# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""Stage recovery from seed replay, with and without a recovery segment."""

import json

import h5py
import numpy as np
import pytest

from arx_door.dataset.stages import (
    PLANNED_TRANSITION,
    RECOVERY,
    SEED_REPLAY,
    align_to_seed,
    annotate_generated,
    load_seed_skill,
    stage_labels,
    transition_metrics,
)

PHASES = ['cumotion_approach_knob', 'approach_knob', 'grasp_knob', 'unlock_round_knob',
          'pull_knob_for_gap', 'pull_door_by_knob', 'hold_door_open']


def poses(count, offset=0.0):
    result = np.repeat(np.eye(4)[None], count, axis=0)
    result[:, 0, 3] = offset + np.arange(count) * 0.01
    return result


def seed_fixture():
    """A 20-frame seed: skill frames 4..19 with every knob phase."""
    target = poses(20)
    knob = np.repeat(np.eye(4)[None], 20, axis=0)
    phase = np.array([0] * 4 + [1] * 4 + [2] * 2 + [3] * 3 + [4] * 2 + [5] * 3 + [6] * 2)
    return target, knob, phase


def generated_fixture(target, knob, *, planned, replay_from, recovery=0, shift=(0.5, 0.2, 0.0)):
    """Planned frames, then the seed skill tail from ``replay_from`` moved by ``shift``."""
    anchor = np.eye(4)
    anchor[:3, 3] = shift
    tail = anchor @ target[replay_from:]
    head = poses(planned + recovery, offset=-1.0)
    gen_target = np.concatenate((head, tail))
    gen_knob = np.repeat((anchor @ knob[4])[None], len(gen_target), axis=0)
    index = np.ones(len(gen_target), dtype=np.int64)
    index[planned:] = 2 if recovery else 1
    return gen_target, gen_knob, index


def test_nominal_replay_is_aligned_and_labelled():
    target, knob, phase = seed_fixture()
    gen_target, gen_knob, index = generated_fixture(target, knob, planned=5, replay_from=4)
    alignment = align_to_seed(gen_target, gen_knob, target, knob, seed_start=4, seed_end=20,
                              transition_index=index)
    assert alignment.replay_start == 5 and alignment.recovery_start is None
    np.testing.assert_array_equal(alignment.seed_frame[5:], np.arange(4, 20))
    assert (alignment.source[:5] == PLANNED_TRANSITION).all()
    assert (alignment.source[5:] == SEED_REPLAY).all()
    labels = stage_labels(alignment, phase, PHASES)
    np.testing.assert_array_equal(np.bincount(labels), [9, 2, 3, 7])


def test_recovery_segment_and_trimmed_replay_are_separated():
    target, knob, phase = seed_fixture()
    gen_target, gen_knob, index = generated_fixture(target, knob, planned=3, recovery=2, replay_from=6)
    alignment = align_to_seed(gen_target, gen_knob, target, knob, seed_start=4, seed_end=20,
                              transition_index=index)
    assert alignment.recovery_start == 3 and alignment.replay_start == 5
    assert alignment.to_json()['first_replayed_seed_frame'] == 6
    assert (alignment.source[3:5] == RECOVERY).all()
    assert stage_labels(alignment, phase, PHASES)[:7].tolist() == [0] * 7


def test_a_modified_skill_is_not_mistaken_for_a_replay():
    target, knob, _ = seed_fixture()
    gen_target, gen_knob, index = generated_fixture(target, knob, planned=5, replay_from=4)
    gen_target[-1, 2, 3] += 0.01
    with pytest.raises(ValueError, match='does not end with a replay'):
        align_to_seed(gen_target, gen_knob, target, knob, seed_start=4, seed_end=20,
                      transition_index=index)


def test_transition_metrics_detect_a_wrong_way_branch():
    straight = np.linspace([0, 1, 1.5, 0, 0, 0], [-0.2, 1.8, 1.3, 0.5, -0.6, 0], 50)
    assert transition_metrics(straight, 49)['path_ratio'] == pytest.approx(1.0)
    assert transition_metrics(straight, 49)['max_overshoot_rad'] == pytest.approx(0.0, abs=1e-12)
    detour = straight.copy()
    detour[10:30, 0] += 0.4
    metrics = transition_metrics(detour, 49)
    assert metrics['max_overshoot_rad'] == pytest.approx(0.4 - 0.2 * 10 / 49)
    assert metrics['path_ratio'] > 1.3


def test_hdf5_round_trip_matches_the_in_memory_alignment(tmp_path):
    target, knob, phase = seed_fixture()
    seed_path = tmp_path / 'seed.hdf5'
    with h5py.File(seed_path, 'w') as file:
        demo = file.create_group('data/demo_0')
        info = demo.create_group('obs/datagen_info')
        info['target_eef_pose/link6'] = target
        info['object_pose/knob'] = knob
        start, term = np.zeros((20, 1), np.uint8), np.zeros((20, 1), np.uint8)
        start[4], term[19] = 1, 1
        info['subtask_start_signals/knob_interaction'] = start
        info['subtask_term_signals/knob_interaction'] = term
        diagnostics = demo.create_group('obs/diagnostics')
        diagnostics.attrs['phase_names'] = json.dumps(PHASES)
        diagnostics['phase_id'] = phase.astype(np.uint8)
    seed = load_seed_skill(seed_path)
    assert (seed.start, seed.end) == (4, 20)
    gen_target, gen_knob, index = generated_fixture(target, knob, planned=5, replay_from=4)
    with h5py.File(tmp_path / 'generated.hdf5', 'w') as file:
        demo = file.create_group('data/demo_0')
        demo['obs/datagen_info/target_eef_pose/link6'] = gen_target
        demo['obs/datagen_info/object_pose/knob'] = gen_knob
        demo['obs/diagnostics/transition_index'] = index[:, None]
        demo['obs/joint_pos'] = np.linspace(np.zeros(7), np.ones(7), len(gen_target))
        result = annotate_generated(demo, seed)
    assert result['alignment'].replay_start == 5
    assert result['transition']['frames'] == 5
