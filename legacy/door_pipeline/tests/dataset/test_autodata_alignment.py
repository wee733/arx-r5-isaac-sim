"""A moved door must retain correct source-frame labels, never guessed labels."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/door/dataset'))
from export_autodata_lerobot import stage_alignment


def test_rigid_retarget_labels_and_reject_wrong_geometry(tmp_path):
    count, start = 30, 4
    source = np.zeros((count, 8), dtype=np.float32)
    source[:, :3] = np.column_stack([np.linspace(.1, .5, count), np.full(count, .2), np.full(count, .7)])
    source[:, 3:7] = Rotation.from_euler('z', np.linspace(0., .6, count)[:, None]).as_quat()
    source[:, 7] = .02
    delta = np.eye(4)
    delta[:3, :3] = Rotation.from_euler('z', 12., degrees=True).as_matrix()
    delta[:3, 3] = [.02, -.01, .04]
    retargeted = source[start:].copy()
    retargeted[:, :3] = source[start:, :3] @ delta[:3, :3].T + delta[:3, 3]
    retargeted[:, 3:7] = (Rotation.from_matrix(delta[:3, :3]) * Rotation.from_quat(source[start:, 3:7])).as_quat()
    # A free-space transit is unrelated to the source skill and must be labeled
    # separately; interaction labels only follow the fully matched rigid suffix.
    generated = np.concatenate([np.zeros((3, 8)), retargeted])
    with h5py.File(tmp_path / 'source.hdf5', 'w') as seed:
        seed['actions'] = source
        seed['obs/datagen_info/subtask_start_signals/knob_interaction'] = np.arange(count) >= start
        seed['obs/datagen_info/object_pose/door'] = np.broadcast_to(np.eye(4), (count, 4, 4))
        seed['obs/diagnostics/phase_id'] = np.r_[np.zeros(15, dtype=int), np.ones(15, dtype=int)]
        seed['obs/diagnostics'].attrs['phase_names'] = json.dumps(['approach_knob', 'grasp_knob'])
        labels, receipt = stage_alignment(generated, seed, delta)
        assert receipt['generated_start'] == 3
        assert receipt['matched_frames'] == count - start
        assert labels[3] != labels[-1]
        with pytest.raises(ValueError, match='Cannot align'):
            stage_alignment(generated, seed, np.eye(4))
        corrupted = generated.copy()
        corrupted[12, 0] += .005
        with pytest.raises(ValueError, match='Cannot align'):
            stage_alignment(corrupted, seed, delta)
