"""Release-frame migration and door-specific composition regressions."""
import numpy as np
import pytest

from door_stack.sim.scenes import venue_3dgs as venue


def test_registered_campaign_layout():
    layout = venue.grid_layout()
    assert len(layout["env_origins"]) == 24
    np.testing.assert_allclose(layout["env_origins"][0], [12.6, -5.4, 0.])
    np.testing.assert_allclose(venue.placement(layout)[:3, 3], [4.120726, .057994, 0.], atol=1e-6)


def test_invalid_registration_fails():
    with pytest.raises(KeyError):
        venue.placement({"scene_frame": "field_center"})
    with pytest.raises(ValueError, match="field_center"):
        venue.placement({"scene_frame": "raw_mesh"})
    with pytest.raises(ValueError, match="homogeneous"):
        venue.placement({"scene_frame": "field_center", "field_to_campaign": np.full((4, 4), np.nan)})


@pytest.mark.isaac
def test_release_composes_as_task_or_visual_background(tmp_path):
    pytest.importorskip('pxr.Usd')
    from pxr import Usd, UsdGeom, UsdPhysics

    source = venue.venue_spec().entry_usd
    path = venue.write_campaign_stage(tmp_path/'campaign.usdc', venue.grid_layout())
    stage = Usd.Stage.Open(str(path))
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    assert not stage.GetPrimAtPath('/Wurenyuan/Aligned/Physics').IsActive()
    assert stage.GetPrimAtPath('/Wurenyuan/Lighting/Fill_23')
    assert not stage.GetPrimAtPath('/Wurenyuan/Aligned/CoreFloor/FlatCollider').IsActive()
    assert UsdGeom.Imageable(stage.GetPrimAtPath('/Wurenyuan/Aligned/CoreFloor/Surface')).ComputeVisibility() == 'inherited'
    hanging = stage.GetPrimAtPath('/Wurenyuan/Aligned/HangingFrames/mesh')
    assert UsdPhysics.CollisionAPI(hanging).GetCollisionEnabledAttr().Get()
    assert UsdGeom.Imageable(hanging).ComputeVisibility() == 'invisible'
    furniture = stage.GetPrimAtPath('/Wurenyuan/Aligned/Furniture')
    assert {p.GetName() for p in furniture.GetChildren()} == {'BlueBox', 'WhiteDesk01', 'WhiteDesk02', 'WhiteDesk03'}
    assert all(UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get() for p in furniture.GetChildren())
    assert len([p for p in stage.Traverse() if p.GetTypeName() == 'OmniNuRecFieldAsset']) == 2

    preview = Usd.Stage.CreateInMemory()
    venue.embed(preview, '/Preview', source, np.eye(4), visual_only=True)
    assert not any(p.IsA(UsdPhysics.Scene) for p in preview.Traverse())
    for p in preview.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            assert not UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get()
        if p.HasAPI(UsdPhysics.CollisionAPI):
            assert not UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
