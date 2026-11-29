# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks of actual USD evidence and both configuration ABIs."""

from types import SimpleNamespace
from pathlib import Path

from pxr import Gf, Plug, Sdf, Usd, UsdPhysics
import pytest

from arx_door.envs import physics


@pytest.fixture(autouse=True, scope='module')
def installed_physx_schema():
    """Register the installed source schema resources without Kit or CUDA."""
    root = Path(__file__).resolve().parents[2]
    plugins = list((root / 'generated/runtime/isaac51/.venv/lib/python3.11/site-packages/isaacsim/extscache').glob(
        'omni.usd.schema.physx-*/plugins/PhysxSchema/resources'))
    if not plugins:
        pytest.skip('source PhysX schema resources are not installed')
    Plug.Registry().RegisterPlugins(str(plugins[-1]))
    assert Usd.SchemaRegistry().FindAppliedAPIPrimDefinition('PhysxSceneAPI')


def source_stage():
    stage = Usd.Stage.CreateInMemory()
    scene = UsdPhysics.Scene.Define(stage, '/physicsScene').GetPrim()
    scene.AddAppliedSchema('PhysxSceneAPI')
    scene.GetAttribute('physics:gravityDirection').Set(Gf.Vec3f(0, 0, -1))
    scene.GetAttribute('physics:gravityMagnitude').Set(9.81)
    for key, value in physics.SOURCE_CPU_SCENE.items():
        # Most source settings are schema defaults, not authored values.
        if key not in ('broadphaseType', 'enableGPUDynamics', 'enableCCD', 'solverType'):
            continue
        kind = Sdf.ValueTypeNames.Bool if isinstance(value, bool) else Sdf.ValueTypeNames.Token
        scene.CreateAttribute('physxScene:' + key, kind).Set(value)
    collider = stage.DefinePrim('/World/Collider', 'Cube')
    UsdPhysics.MaterialAPI.Apply(stage.DefinePrim('/World/ContactMaterial', 'Material'))
    collider.CreateRelationship('material:binding:physics').SetTargets(['/World/ContactMaterial'])
    return stage


def publish_runtime_scene(stage, source):
    prim = stage.GetPrimAtPath('/physicsScene')
    for key, value in source['values'].items():
        kind = (Sdf.ValueTypeNames.Bool if isinstance(value, bool)
                else Sdf.ValueTypeNames.Int if isinstance(value, int)
                else Sdf.ValueTypeNames.Float if isinstance(value, float)
                else Sdf.ValueTypeNames.Token)
        prim.CreateAttribute('physxScene:' + key, kind).Set(value)
    prim.GetAttribute('physics:gravityDirection').Set(Gf.Vec3f(*source['gravity']['gravityDirection']))
    prim.GetAttribute('physics:gravityMagnitude').Set(source['gravity']['gravityMagnitude'])
    material = UsdPhysics.MaterialAPI.Apply(stage.DefinePrim('/physicsScene/defaultMaterial', 'Material'))
    material.CreateStaticFrictionAttr(.5)
    material.CreateDynamicFrictionAttr(.5)
    material.CreateRestitutionAttr(0)
    prim.CreateRelationship('material:binding:physics').SetTargets(['/physicsScene/defaultMaterial'])


@pytest.mark.parametrize('backend_name', ['physx', 'physics'])
def test_source_cpu_configures_each_abi_without_editing_actor_or_material(backend_name):
    stage = source_stage()
    source = physics.source_cpu_scene_settings(stage)
    # A reviewed authored source value takes precedence over the schema fallback.
    stage.GetPrimAtPath('/physicsScene').CreateAttribute(
        'physxScene:frictionCorrelationDistance', Sdf.ValueTypeNames.Float).Set(.031)
    stage.GetPrimAtPath('/physicsScene').GetAttribute('physics:gravityMagnitude').Set(1.62)
    source = physics.source_cpu_scene_settings(stage)
    backend = SimpleNamespace(**{name: None for name in (*physics.CFG_FIELDS, 'solver_type')})
    material = SimpleNamespace(static_friction=.7, dynamic_friction=.6)
    cfg = SimpleNamespace(device='cuda:0', dt=1/120, physics_material=material, **{backend_name: backend})
    physics.configure_physics_profile(cfg, 'lab_default')
    assert cfg.device == 'cuda:0' and backend.enable_ccd is None
    physics.configure_physics_profile(cfg, 'source_cpu', source)
    assert cfg.device == 'cpu' and backend.enable_ccd is True and backend.solver_type == 1
    assert backend.friction_correlation_distance == pytest.approx(.031)
    assert backend.bounce_threshold_velocity == 0
    assert backend.enable_external_forces_every_iteration is False
    assert cfg.gravity == pytest.approx((0, 0, -1.62))
    assert (backend.min_position_iteration_count, backend.max_position_iteration_count,
            backend.min_velocity_iteration_count, backend.max_velocity_iteration_count) == (1, 255, 0, 255)
    assert cfg.physics_material is material and vars(material) == {'static_friction': .7, 'dynamic_friction': .6}
    assert physics.physics_material_bindings(stage) == {
        '/World/Collider.material:binding:physics': ['/World/ContactMaterial']}


def test_real_usd_live_audit_records_lab_default_and_rejects_silent_gpu_override():
    stage = source_stage()
    original = physics.physics_material_bindings(stage)
    source = physics.source_cpu_scene_settings(stage)
    publish_runtime_scene(stage, source)
    cfg = SimpleNamespace(device='cpu', use_fabric=True, physics_prim_path='/physicsScene', dt=1/120)
    evidence = physics.physics_runtime_evidence(stage, cfg, 'cpu', 'source_cpu',
        source_settings=source, original_bindings=original)
    physics.validate_physics_runtime(evidence)
    assert evidence['original_physics_material_binding_count'] == 1
    assert evidence['original_physics_material_bindings_preserved'] is True
    assert evidence['lab_default_material']['values']['staticFriction'] == .5
    # Device text alone is insufficient: read actual live scene properties.
    prim = stage.GetPrimAtPath('/physicsScene')
    prim.GetAttribute('physxScene:broadphaseType').Set('GPU')
    prim.GetAttribute('physxScene:enableGPUDynamics').Set(True)
    prim.GetAttribute('physxScene:enableCCD').Set(False)
    bad = physics.physics_runtime_evidence(stage, cfg, 'cpu', 'source_cpu',
        source_settings=source, original_bindings=original)
    assert bad['physics_scene_values']['enableCCD'] is False
    with pytest.raises(RuntimeError, match='runtime mismatch: broadphaseType=GPU'):
        physics.validate_physics_runtime(bad)
    bad['physics_profile'] = 'lab_default'
    physics.validate_physics_runtime(bad)


def test_source_cpu_rejects_incompatible_source_and_changed_original_material_binding():
    stage = source_stage()
    original = physics.physics_material_bindings(stage)
    source = physics.source_cpu_scene_settings(stage)
    publish_runtime_scene(stage, source)
    stage.GetPrimAtPath('/World/Collider').GetRelationship('material:binding:physics').SetTargets(
        ['/physicsScene/defaultMaterial'])
    cfg = SimpleNamespace(device='cpu', use_fabric=True, physics_prim_path='/physicsScene', dt=1/120)
    evidence = physics.physics_runtime_evidence(stage, cfg, 'cpu', 'source_cpu',
        source_settings=source, original_bindings=original)
    with pytest.raises(RuntimeError, match='material bindings changed'):
        physics.validate_physics_runtime(evidence)
    stage.GetPrimAtPath('/physicsScene').GetAttribute('physxScene:enableCCD').Set(False)
    with pytest.raises(ValueError, match='incompatible enableCCD'):
        physics.source_cpu_scene_settings(stage)


def test_unknown_or_unsupported_profile_fails_before_mutating_config():
    assert physics.physics_device('lab_default', 'cuda:1') == 'cuda:1'
    assert physics.physics_device('source_cpu', 'cuda:1') == 'cpu'
    with pytest.raises(ValueError, match='unknown physics profile'):
        physics.physics_device('unspecified', 'cpu')
    cfg = SimpleNamespace(device='cuda:0', physx=SimpleNamespace(enable_ccd=False))
    with pytest.raises(RuntimeError, match='cannot configure'):
        physics.configure_physics_profile(cfg, 'source_cpu', physics.source_cpu_scene_settings(source_stage()))
    assert cfg.device == 'cuda:0' and cfg.physx.enable_ccd is False


def test_replay_schema_fallback_does_not_replace_recording_schema_default():
    stage = source_stage()
    prim = stage.GetPrimAtPath('/physicsScene')
    class ReplaySchemaPrim:
        def __bool__(self):
            return True
        def GetTypeName(self):
            return prim.GetTypeName()
        def GetAttribute(self, name):
            if name == 'physxScene:enableExternalForcesEveryIteration':
                return SimpleNamespace(Get=lambda: True, HasAuthoredValueOpinion=lambda: False)
            return prim.GetAttribute(name)
    source = physics.source_cpu_scene_settings(SimpleNamespace(GetPrimAtPath=lambda _: ReplaySchemaPrim()))
    assert source['current_schema_values']['enableExternalForcesEveryIteration'] is True
    assert source['values']['enableExternalForcesEveryIteration'] is False
    assert source['value_origins']['enableExternalForcesEveryIteration'] == 'reviewed_sim51_schema_fallback'


@pytest.mark.parametrize('changed_value', ['frictionType', 'timeStepsPerSecond', 'gravity', 'api', 'dt'])
def test_source_cpu_checks_live_friction_timestep_gravity_and_schema(changed_value):
    stage = source_stage()
    source = physics.source_cpu_scene_settings(stage)
    publish_runtime_scene(stage, source)
    cfg = SimpleNamespace(device='cpu', use_fabric=True, physics_prim_path='/physicsScene', dt=1/120)
    prim = stage.GetPrimAtPath('/physicsScene')
    if changed_value == 'frictionType':
        prim.GetAttribute('physxScene:frictionType').Set('oneDirectional')
    elif changed_value == 'timeStepsPerSecond':
        prim.GetAttribute('physxScene:timeStepsPerSecond').Set(60)
    elif changed_value == 'gravity':
        prim.GetAttribute('physics:gravityMagnitude').Set(1.62)
    elif changed_value == 'api':
        prim.RemoveAppliedSchema('PhysxSceneAPI')
    else:
        cfg.dt = 1/60
    evidence = physics.physics_runtime_evidence(stage, cfg, 'cpu', 'source_cpu', source_settings=source)
    with pytest.raises(RuntimeError, match='runtime mismatch|runtime gravity|live PhysxSceneAPI|physics dt'):
        physics.validate_physics_runtime(evidence)
