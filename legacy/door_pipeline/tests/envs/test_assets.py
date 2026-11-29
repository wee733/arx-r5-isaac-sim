"""Offline USD tests: no Kit or simulator is launched."""
from pathlib import Path
import shutil

import pytest

pytest.importorskip('pxr')
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from arx_door.envs.assets import prepare_assets, load_asset_manifest


def _scene(root: Path) -> Path:
    root.mkdir()
    texture = root / 'color.png'
    texture.write_bytes(b'portable test texture')
    path = root / 'scene.usda'
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdPhysics.Scene.Define(stage, '/physicsScene')
    robot = UsdGeom.Xform.Define(stage, '/R5a')
    robot.AddTranslateOp().Set((0.2, -0.9, 0.6))
    for name in ('base_link', *(f'link{i}' for i in range(1, 9))):
        prim = UsdGeom.Xform.Define(stage, '/R5a/' + name).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.5)
    root_joint = UsdPhysics.FixedJoint.Define(stage, '/R5a/root_joint')
    UsdPhysics.ArticulationRootAPI.Apply(root_joint.GetPrim())
    root_joint.CreateBody1Rel().SetTargets(['/R5a/base_link'])
    for index in range(1, 9):
        UsdPhysics.RevoluteJoint.Define(stage, '/R5a/joints/joint' + str(index))
    mimic = stage.GetPrimAtPath('/R5a/joints/joint8')
    mimic.CreateRelationship('physxMimicJoint:rotY:referenceJoint').SetTargets(['/R5a/joints/joint7'])
    mimic.CreateAttribute('drive:angular:physics:stiffness', Sdf.ValueTypeNames.Float).Set(0.0)
    # A material outside the robot subtree must follow the asset when relocated.
    UsdGeom.Scope.Define(stage, '/World/Looks/Shared')
    robot.GetPrim().CreateRelationship('material:binding').SetTargets(['/World/Looks/Shared'])
    shader = stage.GetPrimAtPath('/World/Looks/Shared')
    shader.CreateAttribute('texture', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
    # Internal geometry references otherwise point at a missing flattened prototype.
    UsdGeom.Cube.Define(stage, '/templates/Mesh')
    instance = stage.DefinePrim('/R5a/link6/visual', 'Xform')
    instance.GetReferences().AddInternalReference('/templates/Mesh')
    instance.SetInstanceable(True)
    camera = UsdGeom.Camera.Define(stage, '/R5a/link6/TeachingWristCamera')
    camera.AddTranslateOp().Set((0.1, -0.01, 0.08))
    UsdGeom.Camera.Define(stage, '/World/SkillGenWristCamera')
    UsdGeom.Camera.Define(stage, '/World/OverviewCamera')
    UsdGeom.Xform.Define(stage, '/World/Door')
    UsdGeom.Xform.Define(stage, '/World/Door/root')
    door_joint = UsdPhysics.FixedJoint.Define(stage, '/World/Door/root_joint')
    UsdPhysics.ArticulationRootAPI.Apply(door_joint.GetPrim())
    door_joint.CreateBody1Rel().SetTargets(['/World/Door/root'])
    UsdPhysics.RevoluteJoint.Define(stage, '/World/Door/handle_joint')
    latch = UsdPhysics.PrismaticJoint.Define(stage, '/World/Door/latch_joint')
    latch.GetPrim().CreateRelationship('physxMimicJoint:rotX:referenceJoint').SetTargets(['/World/Door/handle_joint'])
    ground = UsdGeom.Cube.Define(stage, '/World/Ground')
    ground.AddScaleOp().Set((5.0, 5.0, 0.1))
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    support = UsdGeom.Cube.Define(stage, '/World/BaseSupport')
    UsdPhysics.CollisionAPI.Apply(support.GetPrim())
    stage.GetRootLayer().Save()
    return path


def test_assets_are_portable_and_preserve_joint_and_material_relations(tmp_path):
    source = _scene(tmp_path / 'source')
    before = source.read_bytes()
    manifest = prepare_assets(source, tmp_path / 'assets')
    assert source.read_bytes() == before
    assert manifest['camera']['mount_transform'][0][3] == pytest.approx(0.1)
    assert manifest['source_settings']['values']['enableGPUDynamics'] is False
    assert manifest['env_spacing_m'] >= 3.0
    assert manifest['assets']['robot']['initial_pose']['quaternion_xyzw'] == [0.0, 0.0, 0.0, 1.0]
    shutil.move(tmp_path / 'assets', tmp_path / 'mounted')
    shutil.rmtree(source.parent)
    manifest = load_asset_manifest(tmp_path / 'mounted' / 'manifest.json')
    assert load_asset_manifest(manifest) == manifest
    robot = Usd.Stage.Open(manifest['assets']['robot']['usd_path'])
    assert robot.GetDefaultPrim().GetPath() == Sdf.Path('/Asset')
    assert robot.GetPrimAtPath('/Asset/joints/joint8').GetRelationship(
        'physxMimicJoint:rotY:referenceJoint').GetTargets() == [Sdf.Path('/Asset/joints/joint7')]
    assert robot.GetPrimAtPath('/Asset/joints/joint8').GetAttribute('drive:angular:physics:stiffness').Get() == 0
    assert robot.GetPrimAtPath('/Asset/link6').GetAttribute('physics:mass').Get() == 0.5
    assert robot.GetPrimAtPath('/Asset/link6/visual').GetTypeName() == 'Xform'
    assert not robot.GetPrimAtPath('/Asset/link6/visual').IsInstance()
    material = robot.GetDefaultPrim().GetRelationship('material:binding').GetTargets()[0]
    texture = robot.GetPrimAtPath(material).GetAttribute('texture').Get()
    assert Path(texture.resolvedPath).is_file()
    assert not Path(texture.path).is_absolute()
    door = Usd.Stage.Open(manifest['assets']['door']['usd_path'])
    assert door.GetPrimAtPath('/Asset/latch_joint').GetRelationship(
        'physxMimicJoint:rotX:referenceJoint').GetTargets() == [Sdf.Path('/Asset/handle_joint')]
    workcell = Usd.Stage.Open(manifest['assets']['workcell']['usd_path'])
    assert workcell.GetPrimAtPath('/Asset/BaseSupport').HasAPI(UsdPhysics.CollisionAPI)
    assert not workcell.GetPrimAtPath('/Asset/Door')
    assert not workcell.GetPrimAtPath('/Asset/Ground')


def test_missing_assets_fail_before_manifest_publication(tmp_path):
    source = _scene(tmp_path / 'source')
    (source.parent / 'color.png').unlink()
    with pytest.raises(FileNotFoundError):
        prepare_assets(source, tmp_path / 'assets')
    assert not (tmp_path / 'assets' / 'manifest.json').exists()


def test_nonempty_output_and_external_manifest_paths_are_rejected(tmp_path):
    source = _scene(tmp_path / 'source')
    output = tmp_path / 'assets'
    output.mkdir()
    (output / 'user-data').write_text('preserve')
    with pytest.raises(FileExistsError):
        prepare_assets(source, output)
    with pytest.raises(ValueError, match='relative'):
        load_asset_manifest({'schema': 'arx-autodata-assets-v1', 'asset_root': str(output),
                             'assets': {'robot': {'usd_path': '/outside/robot.usd'}}})


def test_cpu_contract_detects_device_and_collision_config_overwrites():
    from types import SimpleNamespace
    from arx_door.envs.door import _assert_environment_contract
    from arx_door.envs.physics import CFG_FIELDS, SOURCE_CPU_SCENE
    settings = {'values': SOURCE_CPU_SCENE}
    physics = SimpleNamespace(**{field: SOURCE_CPU_SCENE[name] for field, name in CFG_FIELDS.items()}, solver_type=1)
    cfg = SimpleNamespace(sim=SimpleNamespace(dt=1 / 120, render_interval=4, device='cpu',
                                             use_fabric=True, physics=physics), decimation=4,
                          scene=SimpleNamespace(replicate_physics=False, filter_collisions=True, env_spacing=3.0))
    _assert_environment_contract(cfg, 'source_cpu', settings)
    cfg.sim.device = 'cuda:0'
    with pytest.raises(RuntimeError, match='CPU'):
        _assert_environment_contract(cfg, 'source_cpu', settings)
    cfg.sim.device = 'cpu'
    cfg.scene.filter_collisions = False
    with pytest.raises(RuntimeError, match='collision'):
        _assert_environment_contract(cfg, 'source_cpu', settings)
