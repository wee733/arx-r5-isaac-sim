# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""Check that a mid-motion snapshot becomes a genuinely closed trial scene."""

from pathlib import Path
import json
import runpy

import numpy as np
import pytest

pytest.importorskip('pxr')
from pxr import Gf, Sdf, Usd, UsdGeom  # noqa: E402
from helpers import ROOT



def test_camera_canonicalization_supports_runtime_double_quaternion():
    """Pinned XformPrimView writes Quatd; preserve mounting and accept updates."""
    module = runpy.run_path(str(ROOT / 'scripts/door/scene/prepare_door_scene.py'))
    stage = Usd.Stage.CreateInMemory()
    camera = UsdGeom.Camera.Define(stage, '/Camera')
    camera.AddTranslateOp().Set(Gf.Vec3d(.1, -.01, .07))
    camera.AddOrientOp().Set(Gf.Quatf(.5, .5, -.5, -.5))
    before = np.asarray(camera.GetLocalTransformation()).copy()
    module['_canonicalize_xform'](camera.GetPrim())
    np.testing.assert_allclose(np.asarray(camera.GetLocalTransformation()), before, atol=1e-6)
    camera.GetPrim().GetAttribute('xformOp:orient').Set(Gf.Quatd(1, 0, 0, 0))
    np.testing.assert_allclose(np.asarray(camera.GetLocalTransformation())[:3, :3], np.eye(3))


def test_prepared_scene_closes_door_and_moves_mount(tmp_path):
    """Drive targets alone must not leave collision geometry at the old gap."""
    module = runpy.run_path(str(ROOT / 'scripts/door/scene/prepare_door_scene.py'))
    output = tmp_path / 'scene.usd'
    manifest = module['prepare_scene'](
        ROOT / 'generated/door_teaching/upright02/live_scene.usd',
        ROOT / 'generated/door_teaching/upright02/candidate_006',
        output,
        5.0,
    )
    stage = Usd.Stage.Open(str(output))
    assert manifest['asset_resolution']['schema'] == 'arx-usd-local-assets-v1'
    assert manifest['asset_resolution']['validated_local_assets'] == 6
    # 输出目录变化后，纹理仍须解析到仓库中的实体。
    texture_paths = []
    for prim in stage.Traverse():
        for attribute in prim.GetAttributes():
            if attribute.GetTypeName() == Sdf.ValueTypeNames.Asset:
                value = attribute.Get()
                if value and value.path.endswith('.png'):
                    texture_paths.append(value.resolvedPath)
    assert len(texture_paths) == 6
    assert all(path and Path(path).is_file() for path in texture_paths)
    source_camera = stage.GetPrimAtPath('/R5a/link6/TeachingWristCamera')
    tracking_camera = stage.GetPrimAtPath('/World/SkillGenWristCamera')
    assert tracking_camera and tracking_camera.GetTypeName() == 'Camera'
    assert tracking_camera.GetParent().GetPath() == '/World'
    np.testing.assert_allclose(
        np.asarray(UsdGeom.Xformable(tracking_camera).GetLocalTransformation()),
        np.asarray(UsdGeom.Xformable(source_camera).GetLocalTransformation()),
    )
    for name in ('focalLength', 'horizontalAperture', 'verticalAperture', 'clippingRange'):
        assert tracking_camera.GetAttribute(name).Get() == source_camera.GetAttribute(name).Get()
    cache = UsdGeom.XformCache()
    expected = {
        'door_panel': (-0.378, -0.331, 0.0),
        'door_handle': (0.313, -0.3082, 0.928),
        'latch_link': (0.371, -0.3082, 0.928),
        'door_handle/grasp_target': (0.313, -0.3752, 0.928),
    }
    for name, position in expected.items():
        transform = np.asarray(cache.GetLocalToWorldTransform(
            stage.GetPrimAtPath(f'/World/Door/{name}')
        )).T
        np.testing.assert_allclose(transform[:3, 3], position, atol=1e-6)
        np.testing.assert_allclose(transform[:3, :3], np.eye(3), atol=1e-6)
    support = cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/BaseSupport'))
    np.testing.assert_allclose(
        np.asarray(support.ExtractTranslation())[:2],
        manifest['placement']['position'][:2], atol=1e-7,
    )


def _protected_scene_values(stage):
    """Record physical, geometry, camera and knob values from the actual composed scene."""
    values = {}
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        for attribute in prim.GetAttributes():
            name = attribute.GetName()
            protected = (
                name.startswith(('physics:', 'physx', 'state:', 'xformOp'))
                or (prim.IsA(UsdGeom.Gprim) and name != 'primvars:displayColor')
                or prim.IsA(UsdGeom.Camera)
                or path.startswith(('/R5a', '/World/Door/door_handle'))
            )
            if protected:
                values[(path, name)] = (repr(attribute.Get()), tuple(attribute.GetConnections()))
        for relationship in prim.GetRelationships():
            name = relationship.GetName()
            if name.startswith(('physics:', 'physx', 'material:binding:physics')):
                values[(path, name)] = tuple(relationship.GetTargets())
    return values


def test_radius_override_moves_actual_base_and_cuboids_without_changing_source(tmp_path, monkeypatch):
    """A real USD placement override remains independent of the reviewed source."""
    module = runpy.run_path(str(ROOT / 'scripts/door/scene/prepare_door_scene.py'))
    prepare = module['prepare_scene']
    seed = module['load_seed'](ROOT / 'generated/door_teaching/upright02/candidate_006')
    original_metadata = json.loads(json.dumps(seed.metadata))
    monkeypatch.setitem(prepare.__globals__, 'load_seed', lambda *args, **kwargs: seed)
    source = ROOT / 'generated/door_teaching/upright02/live_scene.usd'
    baseline, override = tmp_path / 'baseline.usd', tmp_path / 'radius063.usd'
    original = prepare(source, seed.path, baseline, 30)
    manifest = prepare(source, seed.path, override, 30, radius_m=.63)
    assert seed.metadata == original_metadata
    assert original['config']['radius_m'] == .59
    assert manifest['config']['radius_m'] == .63
    assert manifest['source_seed'] == original['source_seed'] == str(seed.path)
    assert json.loads(override.with_suffix('.json').read_text())['config']['radius_m'] == .63

    stages = [Usd.Stage.Open(str(path)) for path in (baseline, override)]
    cache = UsdGeom.XformCache()
    world_from_base = np.asarray(cache.GetLocalToWorldTransform(
        stages[1].GetPrimAtPath('/R5a'))).T
    handle = np.asarray(manifest['handle_world_xyz'])
    np.testing.assert_allclose(world_from_base[:3, 3], manifest['placement']['position'], atol=1e-7)
    assert np.linalg.norm(world_from_base[:2, 3] - handle[:2]) == pytest.approx(.63)
    direction = handle[:2] - world_from_base[:2, 3]
    np.testing.assert_allclose(world_from_base[:2, 0], direction / np.linalg.norm(direction), atol=1e-7)
    support = np.asarray(cache.GetLocalToWorldTransform(
        stages[1].GetPrimAtPath('/World/BaseSupport'))).T
    np.testing.assert_allclose(support[:3, 3],
                               [*world_from_base[:2, 3], world_from_base[2, 3] / 2], atol=1e-7)
    protected = [_protected_scene_values(stage) for stage in stages]
    for values in protected:
        for key in list(values):
            if key[0] in ('/R5a', '/World/BaseSupport') and key[1].startswith('xformOp:translate'):
                del values[key]
    assert protected[0] == protected[1]

    exporter = runpy.run_path(str(ROOT / 'scripts/door/scene/export_door_cuboids.py'))['export']
    old_cuboids, new_cuboids = exporter(baseline), exporter(override)
    np.testing.assert_allclose(new_cuboids['metadata']['world_from_base'], world_from_base, atol=1e-7)
    old_by_name = {item['name']: item for item in old_cuboids['cuboids']}
    assert len(old_by_name) == len(new_cuboids['cuboids'])
    base_delta = np.asarray(manifest['placement']['position']) - original['placement']['position']
    expected_center_delta = -world_from_base[:3, :3].T @ base_delta
    for item in new_cuboids['cuboids']:
        previous = old_by_name[item['name']]
        np.testing.assert_allclose(item['size'], previous['size'], atol=1e-7)
        np.testing.assert_allclose(item['quaternion_xyzw'], previous['quaternion_xyzw'], atol=1e-7)
        expected_delta = np.zeros(3) if item['name'] == '/World/BaseSupport' else expected_center_delta
        np.testing.assert_allclose(np.asarray(item['center']) - previous['center'], expected_delta, atol=1e-7)

    for invalid in (0, float('nan')):
        with pytest.raises(ValueError, match='finite and positive'):
            prepare(source, seed.path, tmp_path / 'invalid.usd', 0, radius_m=invalid)


def test_zero_visual_seed_makes_no_appearance_edits():
    """The default path has identical USD attributes, not merely a neutral random tint."""
    module = runpy.run_path(str(ROOT / 'scripts/door/scene/prepare_door_scene.py'))
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Cube.Define(stage, '/World/Ground')
    before = stage.GetRootLayer().ExportToString()
    metadata = module['apply_appearance'](stage, 0)
    assert metadata == {'schema': 'arx-door-appearance-v1', 'visual_seed': 0, 'enabled': False}
    assert stage.GetRootLayer().ExportToString() == before


def test_visual_draw_is_reproducible_without_changing_physics_or_cameras(tmp_path):
    """Offline draws change rendered surfaces on the real asset while protecting mechanics."""
    module = runpy.run_path(str(ROOT / 'scripts/door/scene/prepare_door_scene.py'))
    source = ROOT / 'generated/door_teaching/upright02/live_scene.usd'
    seed = ROOT / 'generated/door_teaching/upright02/candidate_006'
    baseline = tmp_path / 'baseline.usd'
    variant = tmp_path / 'variant.usd'
    repeated = tmp_path / 'repeated.usd'
    module['prepare_scene'](source, seed, baseline, 3)
    metadata = module['prepare_scene'](source, seed, variant, 3, visual_seed=1)
    repeated_metadata = module['prepare_scene'](source, seed, repeated, 3, visual_seed=1)
    assert {key: value for key, value in metadata.items() if key != 'asset_resolution'} == {
        key: value for key, value in repeated_metadata.items() if key != 'asset_resolution'}
    assert metadata['asset_resolution']['destination_layer'] == str(variant)
    assert repeated_metadata['asset_resolution']['destination_layer'] == str(repeated)
    original_stage = Usd.Stage.Open(str(baseline))
    variant_stage = Usd.Stage.Open(str(variant))
    assert _protected_scene_values(original_stage) == _protected_scene_values(variant_stage)
    appearance = metadata['appearance']
    assert appearance['enabled'] is True
    assert appearance['wall_targets'] == []  # The migrated scene contains no background wall.
    assert appearance['background_targets'] == ['/World/Ground']
    for path in module['DOOR_COLOUR_SHADERS']:
        old = original_stage.GetPrimAtPath(path).GetAttribute('inputs:diffuseColor')
        new = variant_stage.GetPrimAtPath(path).GetAttribute('inputs:diffuseColor')
        assert old.Get() != new.Get() and not new.GetConnections()
        np.testing.assert_allclose(new.Get(), appearance['door_rgb'], atol=1e-7)
    for light in appearance['lights']:
        assert 0.8 <= light['intensity'] / light['source_intensity'] <= 1.2
        prim = variant_stage.GetPrimAtPath(light['path'])
        assert prim.GetAttribute('inputs:enableColorTemperature').Get() is True
        assert 4300 <= prim.GetAttribute('inputs:colorTemperature').Get() <= 7300
    colours = [module['appearance_for_seed'](seed)['door_rgb'] for seed in range(1, 7)]
    assert len({tuple(colour) for colour in colours}) == 6
    assert all(0.2 < component < 0.85 for colour in colours for component in colour)
    with pytest.raises(ValueError, match='never overwritten'):
        module['prepare_scene'](source, seed, variant, 3, visual_seed=2)


def test_existing_wall_gets_visual_binding_without_touching_physics(tmp_path):
    """Optional wall surfaces are recoloured only when already present in a source scene."""
    module = runpy.run_path(str(ROOT / 'scripts/door/scene/prepare_door_scene.py'))
    source = ROOT / 'generated/door_teaching/upright02/live_scene.usd'
    seed = ROOT / 'generated/door_teaching/upright02/candidate_006'
    scene = tmp_path / 'scene.usd'
    module['prepare_scene'](source, seed, scene, 0)
    stage = Usd.Stage.Open(str(scene))
    wall = UsdGeom.Cube.Define(stage, '/World/Walls/Back')
    from pxr import UsdPhysics, UsdShade
    UsdPhysics.CollisionAPI.Apply(wall.GetPrim())
    physical_material = UsdShade.Material.Define(stage, '/World/WallPhysicsMaterial')
    UsdPhysics.MaterialAPI.Apply(physical_material.GetPrim()).CreateStaticFrictionAttr(0.6)
    UsdShade.MaterialBindingAPI.Apply(wall.GetPrim()).Bind(
        physical_material, materialPurpose='physics')
    protected = _protected_scene_values(stage)
    metadata = module['apply_appearance'](stage, 7)
    assert metadata['wall_targets'] == ['/World/Walls/Back']
    assert _protected_scene_values(stage) == protected
    assert wall.GetPrim().GetRelationship('material:binding:physics').GetTargets() == [
        physical_material.GetPath()]
