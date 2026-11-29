# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""Data v2 export: ego view, per-frame stage language, recovery crop and overshoot gate."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest
from helpers import ROOT, load_script

EXPORTER = load_script('dataset/export_door_lerobot.py', 'door_export_v2')
PHASES = ['cumotion_approach_knob', 'approach_knob', 'grasp_knob', 'unlock_round_knob',
          'pull_knob_for_gap', 'pull_door_by_knob', 'hold_door_open']
# Seed: 20 frames, knob skill 4..19; phase per seed frame.
SEED_PHASE = np.array([0] * 4 + [1] * 4 + [2] * 2 + [3] * 3 + [4] * 2 + [5] * 3 + [6] * 2)


@pytest.fixture
def workspace():
    runtime = ROOT / 'generated/runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='TEST_ONLY_v2_', dir=runtime) as directory:
        yield Path(directory)


def poses(count, offset=0.0):
    result = np.repeat(np.eye(4)[None], count, axis=0)
    result[:, 0, 3] = offset + np.arange(count) * 0.01
    return result


def write_seed(root):
    path = root / 'seed.hdf5'
    with h5py.File(path, 'w') as file:
        demo = file.create_group('data/demo_0')
        info = demo.create_group('obs/datagen_info')
        info['target_eef_pose/link6'] = poses(20)
        info['object_pose/knob'] = np.repeat(np.eye(4)[None], 20, axis=0)
        start, term = np.zeros((20, 1), np.uint8), np.zeros((20, 1), np.uint8)
        start[4], term[19] = 1, 1
        info['subtask_start_signals/knob_interaction'] = start
        info['subtask_term_signals/knob_interaction'] = term
        diagnostics = demo.create_group('obs/diagnostics')
        diagnostics.attrs['phase_names'] = json.dumps(PHASES)
        diagnostics['phase_id'] = SEED_PHASE.astype(np.uint8)
    return path


def video(path, frames, color):
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', f'color=c={color}:s=640x480:r=30',
                    '-frames:v', str(frames), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(path)],
                   check=True)


def trial(root, name, *, planned, recovery, replay_from, detour=0.0):
    """Generated episode: planned (+recovery) frames, then the seed skill from ``replay_from``."""
    seed = root / 'seed.hdf5'
    if not seed.exists():
        write_seed(root)
    path = root / name
    path.mkdir()
    shift = np.eye(4)
    shift[:3, 3] = [0.5, 0.2, 0.0]
    replay = shift @ poses(20)[replay_from:]
    head = planned + recovery
    count = head + len(replay)
    targets = np.concatenate((poses(head, offset=-1.0), replay))
    index = np.ones((count, 1), np.int64)
    index[planned:head] = 2
    state = np.zeros((count, 7), np.float32)
    state[:, :6] = np.linspace(0.0, 0.5, count)[:, None]
    state[:planned, 0] += detour * np.sin(np.linspace(0, np.pi, planned))
    state[:, 6] = 0.028
    action = state.copy()
    action[:, 0] += 0.001
    camera = np.repeat(np.eye(4, dtype=np.float32)[None], count, axis=0)
    with h5py.File(path / 'generated.hdf5', 'w') as file:
        data = file.create_group('data')
        data.attrs['total'] = count
        data.attrs['env_args'] = json.dumps({'env_name': 'Isaac-ARX-R5-Door-SkillGen-v0'})
        demo = data.create_group('demo_0')
        demo.attrs['success'] = True
        demo.attrs['num_samples'] = count
        demo['actions'] = action
        demo['processed_actions'] = action
        demo['obs/joint_pos'] = state
        demo['obs/diagnostics/timestamp'] = np.arange(count)[:, None] / 30.
        demo['obs/diagnostics/door_joint_pos'] = np.zeros((count, 3))
        demo['obs/diagnostics/transition_index'] = index
        demo['obs/diagnostics/wrist_camera_pose'] = camera
        demo['obs/diagnostics/wrist_camera_expected_pose'] = camera
        demo['obs/datagen_info/target_eef_pose/link6'] = targets
        demo['obs/datagen_info/object_pose/knob'] = np.repeat((shift @ np.eye(4))[None], count, axis=0)
    video(path / 'wrist.mp4', count, 'blue')
    video(path / 'ego.mp4', count, 'red')
    result = {
        'schema': 'arx-door-skillgen-result-v1', 'environment': 'Isaac-ARX-R5-Door-SkillGen-v0',
        'test_only': True, 'angle_deg': 3., 'physics_executed': True, 'success': True,
        'frames': count, 'hdf5_frames': count, 'hdf5_episodes': 1, 'final_door_angle_deg': 31.,
        'source_seed': str(seed), 'behavior_family': 'knob_hold_open',
        'video_alignment': 'pre_action_observation_at_30_hz',
        'physical_audit': {'physics_steps': count, 'final_door_angle_deg': 31.,
                           'max_handle_angle_deg': 44., 'max_latch_m': .0158,
                           'min_camera_clearance_m': .06, 'max_arm_contact_n': 0.,
                           'knob_grasp_observed': True, 'unlock_observed': True,
                           'gap_with_knob_grasp_observed': True},
        'camera_verification': {
            'schema': 'arx-wrist-camera-live-mount-v2', 'mount_link': 'link6',
            'camera_prim_path': '/World/SkillGenWristCamera', 'mount_transform': np.eye(4).tolist(),
            'use_fabric': True, 'frames_verified': count,
            'max_position_error_m': 0., 'max_rotation_error_rad': 0.},
        'artifacts': {'hdf5': 'generated.hdf5', 'wrist_video': 'wrist.mp4', 'ego_video': 'ego.mp4'},
    }
    (path / 'result.json').write_text(json.dumps(result))
    return path


def arguments(workspace, attempts, **options):
    return argparse.Namespace(attempt=[], generated_attempt=list(attempts), batch_report=[],
                              output=workspace / 'TEST_ONLY_v2', task=None, test_only=True,
                              split=None, **options)


def test_stage_language_ego_view_and_recovery_crop(workspace):
    nominal = trial(workspace, 'nominal', planned=4, recovery=0, replay_from=4)
    recovered = trial(workspace, 'recovered', planned=3, recovery=4, replay_from=6)
    args = arguments(workspace, [nominal, recovered], camera=['wrist', 'ego'],
                     stage_language=True, crop_before_recovery=True,
                     max_transition_overshoot=None)
    EXPORTER.export(args)
    out = args.output
    modality = json.loads((out / 'meta/modality.json').read_text())
    assert list(modality['video']) == ['wrist', 'ego']
    assert 'human.stage_description' in modality['annotation']
    tasks = [json.loads(line)['task'] for line in (out / 'meta/tasks.jsonl').read_text().splitlines()]
    assert tasks[0] == EXPORTER.TASKS['knob_hold_open'] and len(tasks) == 5
    first = pq.read_table(out / 'data/chunk-000/episode_000000.parquet').to_pydict()
    # Nominal: 4 planned + 16 replayed seed frames -> approach 8, grasp 2, unlock 3, open 7.
    stages = np.asarray(first['annotation.human.stage_description'])
    assert np.bincount(stages - 1).tolist() == [8, 2, 3, 7]
    assert set(first['annotation.human.task_description']) == {0}
    second = pq.read_table(out / 'data/chunk-000/episode_000001.parquet').to_pydict()
    assert len(second['timestamp']) == 4 + 14
    np.testing.assert_allclose(second['timestamp'], np.arange(18) / 30., atol=1e-6)
    for key in ('observation.images.wrist', 'observation.images.ego'):
        clip = out / f'videos/chunk-000/{key}/episode_000001.mp4'
        assert int(EXPORTER.probe_video(clip)['nb_read_frames']) == 18
    report = json.loads((out / 'meta/door_export_report.json').read_text())
    assert report['sources'][1]['cropped_leading_frames'] == 3
    assert report['sources'][1]['stage_alignment']['frame_source_counts'] == {
        'planned_transition': 3, 'recovery': 4, 'seed_replay': 14}
    with np.load(out / 'diagnostics/episode_000001.npz') as diagnostics:
        assert len(diagnostics['stage']) == 18 and diagnostics['frame_source'][0] == 1
    info = json.loads((out / 'meta/info.json').read_text())
    assert info['total_videos'] == 4


def test_detoured_transitions_are_excluded_with_a_reason(workspace):
    straight = trial(workspace, 'straight', planned=6, recovery=0, replay_from=4)
    detour = trial(workspace, 'detour', planned=6, recovery=0, replay_from=4, detour=0.6)
    args = arguments(workspace, [straight, detour], camera=None, stage_language=False,
                     crop_before_recovery=False, max_transition_overshoot=0.15)
    EXPORTER.export(args)
    report = json.loads((args.output / 'meta/door_export_report.json').read_text())
    assert [Path(item['source']).name for item in report['sources']] == ['straight']
    assert report['excluded_sources'][0]['reason'] == 'transition_overshoot'
    assert report['excluded_sources'][0]['max_overshoot_rad'] > 0.15


def test_ego_view_requires_the_artifact(workspace):
    path = trial(workspace, 'no_ego', planned=4, recovery=0, replay_from=4)
    result = json.loads((path / 'result.json').read_text())
    del result['artifacts']['ego_video']
    (path / 'result.json').write_text(json.dumps(result))
    args = arguments(workspace, [path], camera=['wrist', 'ego'], stage_language=False,
                     crop_before_recovery=False, max_transition_overshoot=None)
    with pytest.raises(ValueError, match='ego video'):
        EXPORTER.export(args)
