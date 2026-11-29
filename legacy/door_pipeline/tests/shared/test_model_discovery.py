# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""The ARX model is the project asset assets/arx_r5a; nothing outside the repo is searched."""

import pytest

from arx_door import runtime


def _model(path):
    (path / 'urdf').mkdir(parents=True)
    (path / 'urdf/r5a_cumotion.urdf').write_text('<robot name="fixture"/>')
    return path


def test_description_comes_from_project_assets(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, 'ROOT', tmp_path / 'project')
    model = _model(tmp_path / 'project/assets/arx_r5a')
    assert runtime.arx_description_dir() == model


def test_sibling_checkouts_and_environment_are_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, 'ROOT', tmp_path / 'project')
    _model(tmp_path / 'B2ARX_Train_12DOF/Isaac_Ros_CuMotion_ArxR5a'
           / 'isaac_ros_manipulation_arx_r5a_robot_description')
    monkeypatch.setenv('ARX_DESCRIPTION_DIR', str(_model(tmp_path / 'chosen-model')))
    with pytest.raises(RuntimeError, match='assets'):
        runtime.arx_description_dir()


def test_real_project_model_has_urdf_and_xrdf():
    description = runtime.arx_description_dir()
    assert (description / runtime.URDF_RELATIVE).is_file()
    assert (description / runtime.XRDF_RELATIVE).is_file()
