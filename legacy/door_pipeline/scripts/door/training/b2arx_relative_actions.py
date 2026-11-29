"""Chunk-start-relative EEF targets for B2ARX single-arm policies."""
import numpy as np
from scipy.spatial.transform import Rotation


def transform_chunk(state, actions, *, inverse=False):
    """Translate in mount axes and compose rotations in the current tool frame."""
    state, actions = np.asarray(state), np.asarray(actions)
    origin = Rotation.from_rotvec(state[3:6])
    target = Rotation.from_rotvec(actions[..., 3:6])
    result = actions.copy()
    if inverse:
        result[..., :3] += state[:3]
        result[..., 3:6] = (origin * target).as_rotvec()
    else:
        result[..., :3] -= state[:3]
        result[..., 3:6] = (origin.inv() * target).as_rotvec()
    return result
