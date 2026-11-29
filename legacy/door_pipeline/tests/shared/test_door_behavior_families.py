# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0
"""Keep legacy edge gates strict while adding a separately identified knob task."""
import ast
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from arx_door.contract import (
    EDGE_REGRASP, KNOB_HOLD_OPEN, behavior_family_from_metadata, evaluate_door_success,
)
from arx_door.demos.seed import (
    FINE_PHASE_ORDER, KNOB_HOLD_PHASE_ORDER, _validate_phase_order,
    build_skillgen_arrays, conversion_report, family_for_seed_dataset, load_attempt,
    macro_skills, write_skillgen_hdf5,
)
from arx_door.demos.review import physical_seed_evidence
from helpers import ROOT



class FK:
    def fk(self, joints):
        m = np.eye(4)
        m[:3, 3] = joints[:3]
        return m


def make_knob_attempt(path, *, native=True):
    path.mkdir()
    phases = (('cumotion_approach_knob',) if native else ()) + KNOB_HOLD_PHASE_ORDER
    count = len(phases)
    door = np.zeros((count, 3))
    door[:, 0] = np.deg2rad([0, 0, 0, 0, 15, 30, 31] if native else [0, 0, 0, 15, 30, 31])
    unlocked = phases.index('unlock_round_knob')
    door[unlocked:, 1] = np.deg2rad(45)
    door[unlocked:, 2] = .02
    contacts = np.zeros((count, 2, 2, 3))
    contacts[:, 0, 0, 0] = -4
    contacts[:, 1, 0, 0] = 4
    state = np.zeros((count, 7))
    state[:, 0] = np.arange(count) * .01
    np.savez_compressed(path/'trajectory.npz', state=state, action=state.copy(),
                        timestamp=np.arange(count)/30, phase=np.array(phases),
                        door=door, contacts=contacts, camera_clearance=np.full(count, .09),
                        arm_contacts=np.zeros((count, 6, 3)))
    metadata = {
        'schema': 'arx-door-teaching-attempt-v1', 'success': True, 'frames': count, 'fps': 30,
        'expert_parameters': {'behavior_family': KNOB_HOLD_OPEN},
        'arm_contact_limit_N': 2, 'viewpoint_guard': {'minimum_clearance_m': .01},
        'scene_placement': {'handle_world_xyz': [.313, -.3752, .928],
                            'placement': {'position': [.313, -.9652, .63],
                                          'quaternion_xyzw': [0, 0, 0, 1]}},
    }
    (path/'episode.json').write_text(json.dumps(metadata))
    return load_attempt(path)


@pytest.mark.parametrize('native', [False, True])
def test_knob_family_converts_to_one_knob_macro_with_explicit_provenance(tmp_path, native):
    seed = make_knob_attempt(tmp_path/'source', native=native)
    evidence = physical_seed_evidence(seed)
    assert evidence['final_contact_object'] == 'knob'
    assert evidence['final_knob_force_dot_n2'] == -16
    arrays = build_skillgen_arrays(seed, FK())
    assert arrays.macro_boundaries == {'knob_interaction': (int(native), len(seed.state))}
    assert set(arrays.subtask_term_signals) == {'knob_interaction'}
    assert arrays.subtask_term_signals['knob_interaction'][:-1].sum() == 0
    path = tmp_path/'source.hdf5'
    write_skillgen_hdf5(arrays, path)
    assert family_for_seed_dataset(path) == KNOB_HOLD_OPEN
    assert conversion_report(arrays, path)['behavior_family'] == KNOB_HOLD_OPEN
    with h5py.File(path) as data:
        assert data['data/demo_0'].attrs['final_contact_object'] == 'knob'
    assert len(macro_skills(EDGE_REGRASP)) == 2
    assert len(macro_skills(KNOB_HOLD_OPEN)) == 1


@pytest.mark.parametrize('failure', ['missing_knob_force', 'same_direction', 'missing_unlock',
                                     'no_gap', 'low_angle', 'camera', 'arm'])
def test_knob_success_label_cannot_replace_physical_evidence(tmp_path, failure):
    seed = make_knob_attempt(tmp_path/'source')
    if failure == 'missing_knob_force': seed.contacts[-1, :, 0] = 0
    elif failure == 'same_direction': seed.contacts[-1, 1, 0] = seed.contacts[-1, 0, 0]
    elif failure == 'missing_unlock': seed.door[:, 2] = 0
    elif failure == 'no_gap': seed.door[4, 0] = np.deg2rad(9)
    elif failure == 'low_angle': seed.door[-1, 0] = np.deg2rad(29)
    elif failure == 'camera': seed.camera_clearance[0] = .009
    elif failure == 'arm': seed.arm_contacts[0, 0, 0] = 2.1
    with pytest.raises(ValueError): physical_seed_evidence(seed)


@pytest.mark.parametrize('loss_frame', [9, 10, 12])
def test_knob_source_cannot_release_after_gap_and_retouch_at_final(tmp_path, loss_frame):
    seed = make_knob_attempt(tmp_path/'source')
    # Two rows per phase let a loss occur late in gap, during the pull, or
    # during final hold, while the last row still has a valid opposing grip.
    values = {key: np.repeat(getattr(seed, key), 2, axis=0) for key in (
        'state', 'action', 'phase', 'door', 'contacts', 'camera_clearance', 'arm_contacts')}
    seed = replace(seed, **values, timestamp=np.arange(14)/30)
    seed.contacts[loss_frame, 0, 0] = 0
    with pytest.raises(ValueError, match=f'first_loss_frame={loss_frame}, contact_fraction=0.833333333'):
        physical_seed_evidence(seed)
    assert np.min(np.linalg.norm(seed.contacts[-1, :, 0], axis=-1)) >= 3


def test_knob_source_cannot_postpone_gap_anchor_until_contact_returns(tmp_path):
    seed = make_knob_attempt(tmp_path/'source')
    values = {key: np.repeat(getattr(seed, key), 2, axis=0) for key in (
        'state', 'action', 'phase', 'door', 'contacts', 'camera_clearance', 'arm_contacts')}
    seed = replace(seed, **values, timestamp=np.arange(14)/30)
    # Row 8 first reaches 15 degrees without either finger. Row 9 restores
    # contact within the same fine gap phase, then holds through final open.
    seed.contacts[8, :, 0] = 0
    with pytest.raises(ValueError, match='first_loss_frame=8, contact_fraction=0.833333333'):
        physical_seed_evidence(seed)


def test_behavior_relabel_and_discontinuous_blocks_are_rejected(tmp_path):
    seed = make_knob_attempt(tmp_path/'source')
    with pytest.raises(ValueError, match='phase order'):
        _validate_phase_order(np.asarray(FINE_PHASE_ORDER), KNOB_HOLD_OPEN)
    with pytest.raises(ValueError, match='phase order'):
        _validate_phase_order(seed.phase, EDGE_REGRASP)
    repeated = np.concatenate((seed.phase, ['approach_knob']))
    with pytest.raises(ValueError, match='contiguous'):
        _validate_phase_order(repeated, KNOB_HOLD_OPEN)
    assert behavior_family_from_metadata({}) == EDGE_REGRASP
    with pytest.raises(ValueError, match='unsupported'):
        behavior_family_from_metadata({'expert_parameters': {'behavior_family': 'fake_knob'}})
    with pytest.raises(ValueError, match='differs'):
        behavior_family_from_metadata({'behavior_family': EDGE_REGRASP,
                                      'expert_parameters': {'behavior_family': KNOB_HOLD_OPEN}})


def test_legacy_hdf_default_and_cross_family_metadata_conflicts(tmp_path):
    path = tmp_path/'legacy.hdf5'
    with h5py.File(path, 'w') as data: data.create_group('data/demo_0')
    assert family_for_seed_dataset(path) == EDGE_REGRASP
    with h5py.File(path, 'a') as data:
        data['data/demo_0'].attrs['behavior_family'] = KNOB_HOLD_OPEN
        data['data'].attrs['behavior_family'] = EDGE_REGRASP
    with pytest.raises(ValueError, match='disagrees'): family_for_seed_dataset(path)


def test_contract_knob_and_legacy_opposition_gates_are_separate():
    metrics = dict(door_angle_rad=np.deg2rad(31), panel_normal=np.array([0, 1, 0]),
                   camera_clearance_m=.09, arm_contact_forces=np.zeros((6, 3)))
    # Forces can oppose along the rotated gripper axis instead of the panel normal.
    forces = np.array([[-4, 0, 0], [4, 0, 0]])
    assert evaluate_door_success(**metrics, finger_forces=forces,
                                 behavior_family=KNOB_HOLD_OPEN).success
    assert not evaluate_door_success(**metrics, finger_forces=forces).success
    assert not evaluate_door_success(**metrics, finger_forces=np.abs(forces),
                                     behavior_family=KNOB_HOLD_OPEN).success


def mdp_functions(names, globals_dict):
    """Execute production functions without importing Kit or opening a stage."""
    path=ROOT/'arx_door/envs/mdp.py'
    tree=ast.parse(path.read_text())
    nodes=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    scope={'torch':torch, **globals_dict}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return SimpleNamespace(**{name:scope[name] for name in names})


def test_approved_live_camera_mount_avoids_sensor_access_and_preserves_obb_math():
    from scipy.spatial.transform import Rotation
    from arx_door.scene.view_guard import point_box_clearance
    panel=np.eye(4);panel[:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix();panel[:3,3]=[2,3,0]
    local=np.eye(4);local[:3,:3]=Rotation.from_euler('zy',[125,15],degrees=True).as_matrix();local[:3,3]=[.8,-.1,.94]
    tool=panel@local
    mount=np.eye(4);mount[:3,3]=[.1044276157,-.0115000179,.0767273606]
    # Quaternion placeholders tag which frame a rotation belongs to.
    rotations={0.:torch.tensor(panel[:3,:3]),1.:torch.tensor(tool[:3,:3])}
    rotate=lambda q,x: x@rotations[float(q[0,0])].T
    math=SimpleNamespace(quat_apply=rotate, quat_apply_inverse=lambda q,x: x@rotations[float(q[0,0])])
    poses={'door_panel':(torch.tensor(panel[None,:3,3]),torch.zeros((1,4),dtype=torch.float64)),
           'link6':(torch.tensor(tool[None,:3,3]),torch.ones((1,4),dtype=torch.float64))}
    scope=dict(_body_pose=lambda asset,name: poses[name], math_utils=math, as_torch=lambda x:x,
               PANEL_BOX_CENTER=(.3795,.0228,.915),PANEL_BOX_HALF_SIZE=(.3625,.019,.395))
    mdp=mdp_functions(['camera_panel_clearance'],scope)
    class Camera:
        @property
        def data(self): raise AssertionError('live guard accessed RTX sensor data')
    class Scene:
        def __init__(self): self.sensors={'wrist_camera':Camera()}
        def __getitem__(self,key): return None
    env=SimpleNamespace(scene=Scene(),cfg=SimpleNamespace(arx_wrist_mount=mount.tolist()))
    camera=(tool@mount)[:3,3]
    box=panel.copy();box[:3,3]=(panel@np.array([.3795,.0228,.915,1]))[:3]
    expected=point_box_clearance(camera,box,np.array([.3625,.019,.395]))
    assert float(mdp.camera_panel_clearance(env)[0,0]) == pytest.approx(expected)
    env.cfg.arx_wrist_mount=None
    env.scene.sensors['wrist_camera']=SimpleNamespace(data=SimpleNamespace(pos_w=torch.tensor(camera[None])))
    assert float(mdp.camera_panel_clearance(env)[0,0]) == pytest.approx(expected)


def test_knob_mdp_uses_knob_vectors_and_29_degree_macro_end():
    from arx_door.contract import normalize_behavior_family
    force=torch.zeros((1,2,2,3));force[0,0,0,0]=-4;force[0,1,0,0]=4
    env=SimpleNamespace(cfg=SimpleNamespace(behavior_family=KNOB_HOLD_OPEN))
    def no_panel(*args): raise AssertionError('knob gate used panel-normal criterion')
    scope=dict(EDGE_REGRASP=EDGE_REGRASP,KNOB_HOLD_OPEN=KNOB_HOLD_OPEN,
               normalize_behavior_family=normalize_behavior_family,
               finger_contacts=lambda env:force,_body_pose=no_panel,
               door_opened=lambda env,*args:torch.tensor([[True]]),
               door_gap_reached=lambda env:torch.tensor([[False]]),
               camera_panel_clearance=lambda env:torch.tensor([[.09]]),
               arm_contact_forces=lambda env:torch.zeros((1,6,3)))
    mdp=mdp_functions(['door_success','knob_macro_completed'],scope)
    assert bool(mdp.door_success(env)[0])
    assert bool(mdp.knob_macro_completed(env)[0])
    env.cfg.behavior_family=EDGE_REGRASP
    assert not bool(mdp.knob_macro_completed(env)[0])
    env.cfg.behavior_family=KNOB_HOLD_OPEN
    force[0,1,0,0]=-4
    assert not bool(mdp.door_success(env)[0])
