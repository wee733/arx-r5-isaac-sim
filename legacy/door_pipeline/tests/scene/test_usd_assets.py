# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""Exact project relocation rejects missing assets before a copied scene renders."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip('pxr')
from pxr import Sdf, Usd, UsdGeom, UsdShade  # noqa: E402

from arx_door.scene.usd_assets import (  # noqa: E402
    PROJECT_ASSETS, copy_flattened_scene, rebase_local_assets,
)
from helpers import ROOT, load_script  # noqa: E402




def asset_layer(value):
    layer = Sdf.Layer.CreateAnonymous('asset_fixture.usda')
    stage = Usd.Stage.Open(layer)
    shader = UsdShade.Shader.Define(stage, '/Texture')
    shader.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(value))
    return layer


def asset_value(layer):
    stage = Usd.Stage.Open(layer)
    return stage.GetPrimAtPath('/Texture').GetAttribute('inputs:file').Get().path


def test_exact_absolute_and_relative_package_suffix_relocations(tmp_path):
    suffix = 'door/textures/Door_panel_white_front_color.png'
    target = PROJECT_ASSETS / suffix
    assert target.is_file()
    for obsolete in (f'/missing/workspace/arx_r5_isaac_sim_bringup/assets/{suffix}',
                     f'../../missing/arx_r5_isaac_sim_bringup/assets/{suffix}'):
        layer = asset_layer(obsolete)
        report = rebase_local_assets(layer, tmp_path / 'old/source.usda', tmp_path / 'new/copied.usda')
        assert len(report['remapped_assets']) == 1
        entry = report['remapped_assets'][0]
        assert entry['source_asset'] == obsolete and entry['resolved_asset'] == str(target.resolve())
        assert (tmp_path / 'new' / asset_value(layer)).resolve() == target.resolve()

    # Even a valid absolute path elsewhere with the same package suffix keeps
    # its authored value; the resolver must not replace it with this repo copy.
    legitimate = tmp_path / 'other/arx_r5_isaac_sim_bringup/assets' / suffix
    legitimate.parent.mkdir(parents=True)
    legitimate.write_bytes(b'other valid local asset')
    for value in (str(legitimate), 'https://example.invalid/remote.png', 'OmniPBR.mdl'):
        layer = asset_layer(value)
        report = rebase_local_assets(layer, tmp_path / 'source.usda', tmp_path / 'copied.usda')
        assert asset_value(layer) == value and not report['remapped_assets']


def test_unknown_and_fuzzy_missing_paths_fail_instead_of_matching_a_basename(tmp_path):
    for value in (
        '/missing/Door_panel_white_front_color.png',
        '/missing/arx_r5_isaac_sim_bringup/assets/WRONG/Door_panel_white_front_color.png',
        '/missing/arx_r5_isaac_sim_bringup/assets/../assets/door/textures/Door_panel_white_front_color.png',
    ):
        with pytest.raises(FileNotFoundError, match='no exact project relocation'):
            rebase_local_assets(asset_layer(value), tmp_path / 'source.usda', tmp_path / 'copied.usda')
    child = Usd.Stage.CreateNew(str(tmp_path / 'child.usda'))
    child.GetRootLayer().subLayerPaths = ['unknown_missing_model.usda']
    child.GetRootLayer().Save()
    source = Usd.Stage.CreateNew(str(tmp_path / 'source.usda'))
    source.GetRootLayer().subLayerPaths = ['child.usda']
    source.GetRootLayer().Save()
    with pytest.raises(FileNotFoundError, match='unknown_missing_model'):
        copy_flattened_scene(tmp_path / 'source.usda', tmp_path / 'copied.usda')
    assert not (tmp_path / 'copied.usda').exists()


def protected_values(stage):
    values = {}
    for prim in stage.Traverse():
        for attribute in prim.GetAttributes():
            if (attribute.GetName().startswith(('physics:', 'physx', 'state:', 'xformOp'))
                    or prim.IsA(UsdGeom.Camera) or prim.IsA(UsdGeom.Gprim)
                    or str(prim.GetPath()).startswith('/R5a')):
                values[(str(prim.GetPath()), attribute.GetName())] = (
                    repr(attribute.Get()), tuple(attribute.GetConnections()))
        for relation in prim.GetRelationships():
            if relation.GetName().startswith(('physics:', 'physx', 'material:binding:physics')):
                values[(str(prim.GetPath()), relation.GetName())] = tuple(relation.GetTargets())
    return values


A005 = ROOT / 'generated/door_teaching/refactor61_A05_20261002/scene.usd'


@pytest.mark.skipif(not A005.is_file(), reason='optional real A005 migration artifact is absent')
def test_actual_expert_flatten_repairs_six_material_files_without_editing_source(tmp_path):
    source = Usd.Stage.Open(str(A005))
    before_layer = source.GetRootLayer().ExportToString()
    before_manifest = A005.with_suffix('.json').read_text()
    runner = load_script('demos/run_door_expert.py', 'expert_asset_runner')
    output = tmp_path / 'expert'
    output.mkdir()
    runner.prepare_scene(SimpleNamespace(scene=A005, output_root=output,
                                         simulation_python=Path(sys.executable)), os.environ.copy())
    manifest = json.loads((output / 'scene.json').read_text())
    assert len(manifest['asset_resolution']['remapped_assets']) == 6
    copied = Usd.Stage.Open(str(output / 'scene.usd'))
    files = []
    for prim in copied.Traverse():
        attribute = prim.GetAttribute('inputs:file')
        if attribute and attribute.GetTypeName() == Sdf.ValueTypeNames.Asset:
            asset = attribute.Get()
            files.append(Path(asset.resolvedPath))
    assert len(files) == 6 and all(path.is_file() for path in files)
    assert {path.resolve() for path in files} == set((PROJECT_ASSETS / 'door/textures').glob('*.png'))
    assert protected_values(copied) == protected_values(source)
    assert source.GetRootLayer().ExportToString() == before_layer
    assert A005.with_suffix('.json').read_text() == before_manifest
