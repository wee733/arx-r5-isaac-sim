# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""CPU contract coverage for the Isaac Lab major-version boundaries."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from arx_door.envs import compat


@pytest.mark.parametrize('version,order,sim,python', [
    ('2.3.0', 'wxyz', '5.1', (3, 11)),
    ('3.0.0-dev', 'xyzw', '6.1', (3, 12)),
])
def test_supported_release_contracts(version, order, sim, python):
    profile = compat.lab_profile(version)
    assert (profile.quaternion_order, profile.expected_sim, profile.expected_python) == (
        order, sim, python,
    )


@pytest.mark.parametrize('version', ['2.2.0', '3.1.0', '4.0.0', '24.2.4', ''])
def test_unknown_release_fails_before_generation(version):
    with pytest.raises(RuntimeError, match='Unsupported Isaac Lab release'):
        compat.lab_profile(version)


def test_source_version_wins_over_distribution_metadata(tmp_path, monkeypatch):
    package = tmp_path / 'source/isaaclab/isaaclab/__init__.py'
    package.parent.mkdir(parents=True)
    package.write_text('', encoding='utf-8')
    (tmp_path / 'VERSION').write_text('3.0.0\n', encoding='utf-8')
    monkeypatch.setattr(
        importlib.util, 'find_spec', lambda name: SimpleNamespace(origin=str(package)),
    )
    monkeypatch.setattr(compat.importlib.metadata, 'version', lambda name: '24.2.4')
    compat._installed_profile.cache_clear()
    try:
        assert compat.lab_profile().quaternion_order == 'xyzw'
    finally:
        compat._installed_profile.cache_clear()


@pytest.mark.parametrize('version', ['2.3.0', '3.0.0'])
@pytest.mark.parametrize('container', [tuple, list, np.asarray, torch.tensor])
def test_quaternion_boundary_round_trip_and_known_order(version, container):
    xyzw = container([0.1, 0.2, 0.3, 0.9])
    native = compat.quaternion_from_xyzw(xyzw, version)
    expected = [0.9, 0.1, 0.2, 0.3] if version.startswith('2') else [0.1, 0.2, 0.3, 0.9]
    np.testing.assert_allclose(native, expected)
    np.testing.assert_allclose(compat.quaternion_to_xyzw(native, version), xyzw)
    assert isinstance(native, type(xyzw))


def test_batched_quaternion_conversion_preserves_tensor_device_and_dtype():
    values = torch.tensor([[0, 0, 0, 1], [1, 0, 0, 0]], dtype=torch.float64)
    native = compat.quaternion_from_xyzw(values, '2.3.0')
    expected = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.float64)
    torch.testing.assert_close(native, expected)
    assert native.device == values.device
    with pytest.raises(ValueError, match='four components'):
        compat.quaternion_from_xyzw(torch.zeros(2, 3), '3.0.0')


def test_proxy_unwrap_is_a_zero_copy_tensor_view():
    tensor = torch.arange(12).reshape(2, 2, 3)
    proxy = SimpleNamespace(torch=tensor, shape=(2, 2))
    assert compat.as_torch(tensor) is tensor
    view = compat.as_torch(proxy)
    assert view.shape == (2, 2, 3)
    view[0, 0, 0] = 17
    assert tensor[0, 0, 0] == 17
    with pytest.raises(TypeError, match='Tensor or ProxyArray'):
        compat.as_torch(np.zeros(3))


@pytest.mark.parametrize('version', ['2.3.0', '3.0.0'])
def test_contacts_keep_normal_force_semantics(version):
    matrix = torch.tensor([[[[0., -4., 0.], [0., 4., 0.]]]])
    net = matrix.sum(dim=2)
    if version.startswith('2'):
        data = SimpleNamespace(force_matrix_w=matrix, net_forces_w=net)
    else:
        data = SimpleNamespace(
            normal_force_matrix_w=SimpleNamespace(torch=matrix),
            net_normal_forces_w=SimpleNamespace(torch=net),
        )
    assert compat.contact_force_matrix(data, version) is matrix
    assert compat.net_contact_forces(data, version) is net


@pytest.mark.parametrize('version', ['2.3.0', '3.0.0'])
def test_target_write_retains_joint_and_environment_selection(version):
    calls = []
    targets = torch.tensor([[0.028, 0.028]])
    if version.startswith('2'):
        asset = SimpleNamespace(
            set_joint_position_target=lambda value, **kwargs: calls.append((value, kwargs)),
        )
    else:
        command = SimpleNamespace(
            set_position_index=lambda value, **kwargs: calls.append((value, kwargs)),
        )
        asset = SimpleNamespace(actuators=SimpleNamespace(target_command=command))
    compat.set_joint_position_target(asset, targets, joint_ids=[6, 7], env_ids=[1], profile=version)
    assert calls[0][0] is targets
    assert calls[0][1] == {'joint_ids': [6, 7], 'env_ids': [1]}


def test_mimic_api_guard_reports_changed_subtask_hooks():
    class MissingHooks:
        pass

    with pytest.raises(RuntimeError, match='Unsupported Isaac Lab Mimic API'):
        compat.validate_mimic_api(MissingHooks)


def test_installed_lab_math_and_proxy_match_nonidentity_pose():
    """Exercise native math in both stacks and the real Lab 3 vector layout."""
    profile = compat.lab_profile()
    rotation = np.asarray([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    quat_xyzw = torch.tensor([[0., 0., np.sqrt(0.5), np.sqrt(0.5)]], dtype=torch.float32)
    native = compat.quaternion_from_xyzw(quat_xyzw, profile)
    if profile.proxy_arrays:
        math = pytest.importorskip('isaaclab.utils.math')
        proxy_module = pytest.importorskip('isaaclab.utils.warp.proxy_array')
        warp = pytest.importorskip('warp')
        proxy = proxy_module.ProxyArray(warp.array(native.numpy(), dtype=warp.quatf, device='cpu'))
        native = compat.as_torch(proxy)
    else:
        # Lab 2's utils/__init__ imports pxr, which is only exposed after Kit
        # starts. Load its genuine math source directly for this CPU test.
        package = importlib.util.find_spec('isaaclab')
        source = Path(package.origin).parent / 'utils/math.py'
        spec = importlib.util.spec_from_file_location('_arx_legacy_lab_math', source)
        math = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = math
        spec.loader.exec_module(math)
    matrix = math.matrix_from_quat(native)
    np.testing.assert_allclose(matrix.numpy()[0], rotation, atol=2e-7)
    actual_xyzw = compat.quaternion_to_xyzw(native, profile)
    torch.testing.assert_close(actual_xyzw, quat_xyzw)
