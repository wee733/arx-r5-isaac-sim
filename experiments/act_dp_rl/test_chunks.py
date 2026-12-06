import numpy as np

from .train import chunk_labels


def test_delta_reference_and_episode_end():
    measured = np.array([[1]*6, [2]*6, [10]*6], dtype='f4')
    commands = np.column_stack((measured + .125, np.array([0., .028, 0.], dtype='f4')))
    labels, pad, mean, scale = chunk_labels(measured, commands, np.array([2, 2, 3]))
    reconstructed = measured[:, None, :6] + labels[:, :, :6]*scale + mean
    np.testing.assert_allclose(reconstructed[0, :2], commands[:2, :6], atol=1e-6)
    np.testing.assert_allclose(reconstructed[1, 0], commands[1, :6], atol=1e-6)
    np.testing.assert_array_equal((~pad).sum(axis=1), [2, 1, 1])
    np.testing.assert_array_equal(labels[0, :2, 6], [0., 1.])
