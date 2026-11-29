# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0
"""The ARX descriptors load through AutoData's own loaders; no simulator starts.

Run by scripts/door/run_tests.sh with the pinned submodule on PYTHONPATH.
"""

import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import torch

pytest.importorskip('autodata_core.pool')

from autodata_core.pool import DataGenInfoPool
from autodata_interfaces.embodiments import embodiment_adapter_from_yaml
from autodata_interfaces.env.env_profile import EnvironmentProfile
from autodata_interfaces.tasks.task_descriptor import TaskDescriptor
from autodata_interfaces.tasks.task_descriptor_utils import resolve_task_algorithm

from arx_door.autodata import accept, source
from door_stack.autodata_plugin import register
from arx_door.envs.door import ENV_NAME, IK_ABS_ACTION_DIM
from helpers import ROOT

CONFIGS = ROOT / 'configs/autodata'
TASK = CONFIGS / 'tasks/arx_door_knob_hold_open.yaml'
EMBODIMENT = CONFIGS / 'embodiments/arx_r5a.yaml'
PROFILE = CONFIGS / 'env_profiles/arx_door.yaml'
FRAMES, START = 40, 12


class TranslationFK:
    """Planar stand-in: link6 sits at the first three joints, unrotated."""

    def fk(self, joints):
        pose = np.eye(4)
        pose[:3, 3] = joints[:3]
        return pose


def _pose(position, yaw=0.0):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler('z', yaw).as_matrix()
    pose[:3, 3] = position
    return pose


def _manifest(base, door):
    def entry(pose):
        return {'initial_pose': {'position': pose[:3, 3].tolist(),
                                 'quaternion_xyzw': Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(),
                                 'scale': [1., 1., 1.]}}
    return {'assets': {'robot': entry(base), 'door': entry(door)}}


def _write_seed(path, base, door, knob_offset=(0.3, -0.07, 0.9)):
    """Expert seed in the scripts/door/demos layout: joint actions, world-frame poses."""
    joints = np.stack([np.linspace(.2, .5, FRAMES), np.linspace(0, .1, FRAMES),
                       np.full(FRAMES, .4)], axis=1)
    state = np.concatenate([joints, np.zeros((FRAMES, 3)), np.full((FRAMES, 1), .02)], axis=1)
    action = state.copy()
    action[:, 6] = np.linspace(.044, 0, FRAMES)
    eef = np.stack([base @ TranslationFK().fk(q) for q in state[:, :6]])
    target = np.stack([base @ TranslationFK().fk(q) for q in action[:, :6]])
    knob = np.repeat((door @ _pose(knob_offset))[None], FRAMES, 0)
    start = np.zeros((FRAMES, 1), np.uint8)
    start[START:] = 1
    term = np.zeros((FRAMES, 1), np.uint8)
    term[-1] = 1
    with h5py.File(path, 'w') as file:
        data = file.create_group('data')
        data.attrs['behavior_family'] = 'knob_hold_open'
        demo = data.create_group('demo_0')
        demo.attrs['behavior_family'] = 'knob_hold_open'
        demo['actions'] = action.astype(np.float32)
        info = 'obs/datagen_info/'
        demo[info + 'eef_pose/link6'] = eef.astype(np.float32)
        demo[info + 'target_eef_pose/link6'] = target.astype(np.float32)
        demo[info + 'object_pose/knob'] = knob.astype(np.float32)
        demo[info + 'object_pose/panel'] = np.repeat(door[None], FRAMES, 0).astype(np.float32)
        demo[info + 'subtask_start_signals/knob_interaction'] = start
        demo[info + 'subtask_term_signals/knob_interaction'] = term
        demo['obs/diagnostics/joint_state'] = state.astype(np.float32)


@pytest.fixture
def converted(tmp_path, monkeypatch):
    base, door = _pose([0.1, -0.9, 0.6], yaw=1.2), _pose([0., 0., 0.])
    seed, manifest = tmp_path / 'seed.hdf5', tmp_path / 'manifest.json'
    _write_seed(seed, base, door)
    manifest.write_text(json.dumps(_manifest(base, door)))
    import arx_door.kinematics
    monkeypatch.setattr(arx_door.kinematics, 'ArmKinematics', lambda _: TranslationFK())
    output = tmp_path / 'source.hdf5'
    report = source.convert_seed(seed, manifest, output, tmp_path / 'unused.urdf')
    return output, report, base, door


def test_descriptors_load_through_official_loaders():
    assert resolve_task_algorithm(None, str(TASK)) == 'skillgen'
    task = TaskDescriptor.from_yaml(str(TASK))
    adapter = embodiment_adapter_from_yaml(str(EMBODIMENT))
    task.validate_embodiment(adapter)
    assert type(adapter).__name__ == 'AbsolutePoseEmbodimentAdapter'
    assert adapter.action_dim == IK_ABS_ACTION_DIM
    assert adapter.reference_frame == {'asset_name': 'robot'}
    profile = EnvironmentProfile.from_yaml(str(PROFILE))
    assert (profile.base_env, profile.planner) == (ENV_NAME, 'arx_r5a_door')
    assert [subtask.object_ref for subtask in task.subtasks['link6']] == ['door']


def test_converted_seed_feeds_the_official_pool_and_codec(converted):
    output, report, base, door = converted
    task = TaskDescriptor.from_yaml(str(TASK))
    adapter = embodiment_adapter_from_yaml(str(EMBODIMENT))
    pool = DataGenInfoPool.from_hdf5(file_path=str(output), task_descriptor=task, embodiment_adapter=adapter,
                                     device='cpu', uses_start_signals=True)
    assert pool.num_datagen_infos == 1
    assert pool.subtask_boundaries == {'link6': [[(START, FRAMES)]]}
    info = pool.datagen_infos[0]
    with h5py.File(output) as file:
        actions = torch.as_tensor(file['data/demo_0/actions'][:])
        assert json.loads(file['data'].attrs['env_args'])['env_name'] == ENV_NAME
    decoded = adapter.action_to_target_eef_pose(actions)['link6']
    assert torch.allclose(decoded, info.target_eef_pose['link6'].to(decoded.dtype), atol=1e-6)
    # Everything is in the robot root frame; the door pose is the inverse placement.
    assert np.allclose(info.object_poses['door'][0].numpy(), np.linalg.inv(base) @ door, atol=1e-6)
    assert report['episodes']['demo_0']['base_vs_bundle_placement']['position_m'] < 1e-6


def test_seed_from_another_placement_is_rejected(tmp_path, monkeypatch):
    base, door = _pose([0.1, -0.9, 0.6], yaw=1.2), _pose([0., 0., 0.])
    seed, manifest = tmp_path / 'seed.hdf5', tmp_path / 'manifest.json'
    _write_seed(seed, base, door)
    manifest.write_text(json.dumps(_manifest(_pose([0.1, -0.8, 0.6], yaw=1.2), door)))
    import arx_door.kinematics
    monkeypatch.setattr(arx_door.kinematics, 'ArmKinematics', lambda _: TranslationFK())
    with pytest.raises(ValueError, match='robot placement'):
        source.convert_seed(seed, manifest, tmp_path / 'source.hdf5', tmp_path / 'unused.urdf')
    assert not (tmp_path / 'source.hdf5').exists()


def test_register_parses_only_its_own_arguments(tmp_path):
    manifest = tmp_path / 'manifest.json'
    manifest.write_text('{}')
    argv = ['--task', ENV_NAME, '--device', 'cpu', '--num_envs', '2', '--enable_cameras',
            '--assets', str(manifest)]
    args = register.parse_environment_args(argv)
    assert (args.num_envs, args.physics) == (2, 'source_cpu')
    for bad in (argv + ['--unknown'], argv[:-2], [*argv[:3], 'cuda:0', *argv[4:]],
                [a for a in argv if a != '--enable_cameras']):
        with pytest.raises(SystemExit):
            register.parse_environment_args(bad)


def test_recorder_cfg_requires_the_registered_env():
    register._REGISTERED.clear()
    with pytest.raises(RuntimeError, match='external_callback'):
        register.recorder_cfg()


def test_acceptance_keeps_episodes_by_their_final_verdict(tmp_path):
    generated = tmp_path / 'generated.hdf5'
    with h5py.File(generated, 'w') as file:
        data = file.create_group('data')
        for name, verdicts in {'demo_0': [0, 0, 1, 1], 'demo_1': [0, 0, 1, 0], 'demo_2': [0, 0, 0, 0]}.items():
            demo = data.create_group(name)
            demo['actions'] = np.zeros((4, IK_ABS_ACTION_DIM), np.float32)
            demo[accept.VERDICT] = np.array(verdicts, bool)[:, None]
            diagnostics = demo['obs/diagnostics']
            door = np.array([[0, 0, 0], [0, .8, .016], [.6, .8, .016], [.6, .8, .016]])
            if name == 'demo_2':
                door[:] = 0
            forces = np.zeros((4, 2, 2, 3))
            forces[:, 0, 0, 0], forces[:, 1, 0, 0] = 4, -4
            if name == 'demo_1':
                forces[-1] = 0
            for key, value in dict(door_joint_pos=door, finger_contacts=forces,
                                   arm_contacts=np.zeros((4, 6, 3)), camera_clearance=np.ones((4, 1)),
                                   panel_pose=np.repeat(np.eye(4)[None], 4, axis=0),
                                   runtime_max_arm_contact_n=np.zeros((4, 1)),
                                   runtime_min_camera_clearance_m=np.ones((4, 1))).items():
                diagnostics[key] = value
    report = accept.filter_accepted(generated, tmp_path / 'accepted.hdf5')
    assert (report['accepted'], report['rejected']) == (['demo_0'], ['demo_1', 'demo_2'])
    with h5py.File(tmp_path / 'accepted.hdf5') as file:
        assert list(file['data']) == ['demo_0'] and file['data'].attrs['total'] == 4
    assert 'continuous_knob_hold' in report['episode_details'][1]['reasons']
    assert report['episode_details'][1]['knob_hold_first_loss_frame'] == 3
    with pytest.raises(FileExistsError):
        accept.filter_accepted(generated, tmp_path / 'accepted.hdf5')
