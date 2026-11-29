# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""Verify the opt-in review gate against real decoded CPU fixture videos."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import h5py
import numpy as np
from PIL import Image
import pytest

from arx_door.runtime import video_tool
from arx_door.demos.seed import (
    FINE_PHASE_ORDER, build_skillgen_arrays, load_attempt, load_seed, write_skillgen_hdf5,
)
from arx_door.demos.review import (
    mark_agent_reviewed_seed, physical_seed_evidence,
)
from arx_door.demos.source_identity import bind_seed_hdf5
from helpers import load_script




def _encode(path, camera, count):
    ffmpeg, environment = video_tool('ffmpeg')
    subprocess.run([ffmpeg, '-v', 'error', '-y', '-framerate', '30', '-i',
                    str(path / camera / '%06d.png'), '-frames:v', str(count),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(path / f'{camera}.mp4')],
                   env=environment, check=True, capture_output=True, timeout=30)


@pytest.fixture(scope='module')
def pending_recording(tmp_path_factory):
    """Synthetic test-only trajectory, with actual tiny encoded videos."""
    path = tmp_path_factory.mktemp('source_review_fixture')
    count = len(FINE_PHASE_ORDER)
    door = np.zeros((count, 3), dtype=np.float64)
    door[:, 0] = np.linspace(0, np.deg2rad(30), count)
    door[3:, 1] = np.deg2rad(45)
    door[3:, 2] = .02
    normal = np.stack((np.sin(door[:, 0]), np.cos(door[:, 0]), np.zeros(count)), axis=1)
    contacts = np.zeros((count, 2, 2, 3))
    contacts[:, 0, 0, 0] = -4
    contacts[:, 1, 0, 0] = 4
    contacts[:, 0, 1] = -4 * normal
    contacts[:, 1, 1] = 4 * normal
    state = np.zeros((count, 7))
    state[:, 0] = np.linspace(0, .3, count)
    state[:, 6] = np.linspace(.028, 0, count)
    np.savez_compressed(path / 'trajectory.npz', state=state, action=state.copy(),
                        timestamp=np.arange(count) / 30, phase=np.asarray(FINE_PHASE_ORDER),
                        door=door, contacts=contacts, camera_clearance=np.full(count, .02),
                        arm_contacts=np.zeros((count, 6, 3)))
    metadata = {
        'schema': 'arx-door-teaching-attempt-v1', 'success': True,
        'quality_status': 'pending', 'review_required': True, 'review_status': 'pending',
        'frames': count, 'fps': 30, 'safety_events': [], 'arm_contact_limit_N': 40,
        'viewpoint_guard': {'minimum_clearance_m': .01},
        'scene_placement': {'seed': 0, 'handle_world_xyz': [.313, -.3752, .928],
                            'placement': {'position': [.313, -.9652, .63],
                                          'quaternion_xyzw': [0, 0, 0, 1]}},
    }
    (path / 'episode.json').write_text(json.dumps(metadata))
    for camera in ('wrist', 'overview'):
        (path / camera).mkdir()
        for index in range(count):
            Image.new('RGB', (32, 32), (index * 15, 80, 100)).save(
                path / camera / f'{index:06d}.png')
        _encode(path, camera, count)
    return path


@pytest.fixture
def attempt(pending_recording, tmp_path):
    return Path(shutil.copytree(pending_recording, tmp_path / 'attempt'))


def _review(path):
    return mark_agent_reviewed_seed(
        path, confirm_visual_review=True,
        visual_evidence=['wrist/000003.png', 'overview/000011.png'],
        visual_review_notes='Test fixture declaration of the complete knob, gap, edge and hold sequence.',
    )


def test_agent_review_requires_opt_in_and_preserves_human_pending(attempt, tmp_path, monkeypatch):
    review = _review(attempt)
    metadata = json.loads((attempt / 'episode.json').read_text())
    assert metadata['quality_status'] == 'agent_reviewed_seed'
    assert metadata['review_required'] is True
    assert metadata['review_status'] == metadata['human_review_status'] == 'pending'
    assert review['video_evidence']['wrist']['decoded_frames'] == len(FINE_PHASE_ORDER)
    with pytest.raises(ValueError, match='user-approved'):
        load_seed(attempt)
    seed = load_seed(attempt, allow_agent_reviewed=True)

    class FK:
        def fk(self, joints):
            result = np.eye(4)
            result[:3, 3] = joints[:3]
            return result

    output = tmp_path / 'seed.hdf5'
    write_skillgen_hdf5(build_skillgen_arrays(seed, FK()), output)
    # Binding is the library gate the AutoData source conversion relies on.
    with pytest.raises(ValueError, match='user-approved'):
        bind_seed_hdf5(attempt, output, FK())
    assert bind_seed_hdf5(attempt, output, FK(), allow_agent_reviewed=True)['human_review_status'] == 'pending'
    with h5py.File(output, 'a') as dataset:
        dataset['data/demo_0'].attrs['source_quality_status'] = 'user_approved_seed'
    with pytest.raises(ValueError, match='HDF5 does not match'):
        bind_seed_hdf5(attempt, output, FK(), allow_agent_reviewed=True)


@pytest.mark.parametrize('failure', ['angle', 'same_face', 'tangential', 'knob', 'unlock', 'gap',
                                     'clearance', 'arm', 'timing', 'phase'])
def test_npz_physical_failures_cannot_be_replaced_by_success_label(attempt, failure):
    seed = load_attempt(attempt)
    if failure == 'angle':
        seed.door[-1, 0] = np.deg2rad(29)
    elif failure == 'same_face':
        seed.contacts[-1, 1, 1] = seed.contacts[-1, 0, 1]
    elif failure == 'tangential':
        seed.contacts[-1, :, 1] = [[0, 0, 8], [0, 0, -8]]
    elif failure == 'knob':
        seed.contacts[:, :, 0] = 0
    elif failure == 'unlock':
        seed.door[:, 2] = 0
    elif failure == 'gap':
        seed.door[4, 0] = np.deg2rad(9)
    elif failure == 'clearance':
        seed.camera_clearance[0] = .009
    elif failure == 'arm':
        seed.arm_contacts[0, 0, 0] = 41
    elif failure == 'timing':
        seed.timestamp[1] += .001
    elif failure == 'phase':
        seed = replace(seed, phase=seed.phase[:-1])
    with pytest.raises(ValueError):
        physical_seed_evidence(seed)


def test_review_needs_real_images_and_decoded_matching_videos(attempt):
    with pytest.raises(ValueError, match='explicit agent visual'):
        mark_agent_reviewed_seed(attempt, confirm_visual_review=False,
                                 visual_evidence=[], visual_review_notes='observed whole recording')
    (attempt / 'fake.png').write_text('not an image')
    with pytest.raises(ValueError, match='cannot be decoded'):
        mark_agent_reviewed_seed(attempt, confirm_visual_review=True,
                                 visual_evidence=['fake.png'], visual_review_notes='observed whole recording')
    _encode(attempt, 'overview', len(FINE_PHASE_ORDER) - 1)
    with pytest.raises(ValueError, match='decoded frames/FPS'):
        _review(attempt)
    assert not (attempt / 'agent_review.json').exists()
    assert json.loads((attempt / 'episode.json').read_text())['quality_status'] == 'pending'


def test_review_cannot_be_forged_or_outlive_changed_physics(attempt):
    _review(attempt)
    review_path = attempt / 'agent_review.json'
    review = json.loads(review_path.read_text())
    review['physical_evidence']['passed'] = False
    review_path.write_text(json.dumps(review))
    with pytest.raises(ValueError, match='no longer matches'):
        load_seed(attempt, allow_agent_reviewed=True)
    review['physical_evidence']['passed'] = True
    review_path.write_text(json.dumps(review))
    with np.load(attempt / 'trajectory.npz') as data:
        values = {key: data[key].copy() for key in data.files}
    values['action'][0, 0] += .01
    np.savez_compressed(attempt / 'trajectory.npz', **values)
    with pytest.raises(ValueError, match='no longer matches'):
        load_seed(attempt, allow_agent_reviewed=True)


def test_existing_user_approval_is_never_overwritten(attempt):
    metadata = json.loads((attempt / 'episode.json').read_text())
    metadata['quality_status'] = 'user_approved_seed'
    original = json.dumps(metadata)
    (attempt / 'episode.json').write_text(original)
    with pytest.raises(ValueError, match='does not overwrite'):
        _review(attempt)
    assert (attempt / 'episode.json').read_text() == original
    assert not (attempt / 'agent_review.json').exists()
    assert load_seed(attempt).metadata['quality_status'] == 'user_approved_seed'


def test_pre_family_agent_review_still_validates_original_edge_evidence(attempt):
    _review(attempt)
    path=attempt/'agent_review.json'
    review=json.loads(path.read_text())
    for key in ('behavior_family','final_contact_object'):
        review.pop(key)
        review['physical_evidence'].pop(key)
    path.write_text(json.dumps(review))
    assert load_seed(attempt,allow_agent_reviewed=True).metadata['agent_review']['physical_evidence']['passed']


def test_legacy_edge_source_allows_knob_release_after_gap(attempt):
    seed = load_attempt(attempt)
    seed.contacts[5:, :, 0] = 0
    evidence = physical_seed_evidence(seed)
    assert evidence['passed']
    assert 'knob_hold_contact_fraction' not in evidence


def test_agent_review_knob_family_has_own_visual_and_contact_evidence(attempt):
    from arx_door.demos.seed import KNOB_HOLD_PHASE_ORDER
    from arx_door.demos.review import KNOB_VISUAL_SCOPE
    with np.load(attempt/'trajectory.npz') as archive:
        values={key:archive[key].copy() for key in archive.files}
    values['phase']=np.repeat(np.asarray(KNOB_HOLD_PHASE_ORDER),2)
    values['contacts'][:,:,1]=0
    np.savez_compressed(attempt/'trajectory.npz',**values)
    metadata=json.loads((attempt/'episode.json').read_text())
    metadata['expert_parameters']={'behavior_family':'knob_hold_open'}
    (attempt/'episode.json').write_text(json.dumps(metadata))
    review=mark_agent_reviewed_seed(
        attempt,confirm_visual_review=True,
        visual_evidence=['wrist/000004.png','overview/000011.png'],
        visual_review_notes='Test-only visual declaration of knob grasp, unlock and continuous opening.',
    )
    assert review['visual_review']['scope']==KNOB_VISUAL_SCOPE
    assert review['behavior_family']=='knob_hold_open'
    assert review['physical_evidence']['final_knob_force_dot_n2']==-16
    assert load_seed(attempt,allow_agent_reviewed=True).metadata['human_review_status']=='pending'
    for key in ('knob_hold_start_frame', 'knob_hold_checked_frames',
                'knob_hold_first_loss_frame', 'knob_hold_min_finger_force_n'):
        review['physical_evidence'].pop(key)
    (attempt/'agent_review.json').write_text(json.dumps(review))
    assert load_seed(attempt,allow_agent_reviewed=True).metadata['human_review_status']=='pending'
    review['physical_evidence']['knob_hold_contact_fraction'] = .5
    (attempt/'agent_review.json').write_text(json.dumps(review))
    with pytest.raises(ValueError, match='no longer matches'):
        load_seed(attempt,allow_agent_reviewed=True)
    review['physical_evidence']['knob_hold_contact_fraction'] = 1.0
    review['behavior_family']='edge_regrasp'
    (attempt/'agent_review.json').write_text(json.dumps(review))
    with pytest.raises(ValueError,match='behavior family'):
        load_seed(attempt,allow_agent_reviewed=True)
