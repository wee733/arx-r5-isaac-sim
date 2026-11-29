"""Place the released, field-centred Wurenyuan package in a task world."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import yaml

from door_stack.contracts.asset_spec import AssetSpec


ROOT = Path(__file__).resolve().parents[4]


def venue_spec() -> AssetSpec:
    package = Path(os.environ.get("WURENYUAN_ASSET_ROOT", ROOT / "assets/wurenyuan"))
    return AssetSpec.load(package / "asset_spec.yaml")


def placement(config: dict, asset_frame: str) -> np.ndarray:
    if config["scene_frame"] != asset_frame:
        raise ValueError(f"venue placement requires the released {asset_frame} frame")
    transform = np.array(config["field_to_campaign"], dtype=float)
    if (
        transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.array_equal(transform[3], [0, 0, 0, 1])
    ):
        raise ValueError("invalid field_to_campaign homogeneous transform")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or np.linalg.det(rotation) < 0:
        raise ValueError("field_to_campaign rotation must be in SO(3)")
    return transform


def grid_layout() -> dict:
    return yaml.safe_load((ROOT / "configs/sim/wurenyuan_rect24.yaml").read_text())


def _disable(root, paths):
    from pxr import Sdf

    for name in paths:
        relative = Sdf.Path(name)
        prim = root.GetPrimAtPath(relative)
        if (relative.IsAbsolutePath() or not relative.IsPrimPath() or ".." in name.split("/")
                or not prim or not prim.IsDefined()):
            raise ValueError(f"{root.GetPath()}: missing or invalid declared child {name!r}")
        prim.SetActive(False)


def embed(stage, prim_path, spec, transform, *, visual_only):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    venue = UsdGeom.Xform.Define(stage, prim_path)
    venue.GetPrim().GetReferences().AddReference(str(spec.entry_usd))
    venue.MakeMatrixXform().Set(Gf.Matrix4d(transform.T.tolist()))
    _disable(venue.GetPrim(), spec.semantics["standalone_prims"])
    if visual_only:
        for prim in Usd.PrimRange(venue.GetPrim()):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
    else:
        _disable(venue.GetPrim(), [spec.semantics["frames"]["floor"]])
    return venue.GetPrim()


def write_campaign_stage(output, layout):
    from pxr import Usd, UsdGeom
    from door_stack.sim.asset_loader import open_asset

    spec = venue_spec()
    venue_stage = open_asset(spec)
    stage = Usd.Stage.CreateNew(str(output))
    world = UsdGeom.Xform.Define(stage, "/Wurenyuan")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    stage.GetRootLayer().customLayerData = venue_stage.GetRootLayer().customLayerData
    embed(stage, "/Wurenyuan/Aligned", spec, placement(layout, spec.semantics["coordinate_frame"]), visual_only=False)
    add_lighting(stage, "/Wurenyuan/Lighting", layout)
    stage.GetRootLayer().Save()
    return Path(output)


def add_lighting(stage, root, layout):
    from pxr import Gf, UsdGeom, UsdLux

    stage.DefinePrim(root, "Scope")
    dome = UsdLux.DomeLight.Define(stage, root + "/Dome")
    dome.CreateIntensityAttr(666.0)
    key = UsdLux.DistantLight.Define(stage, root + "/Key")
    key.CreateIntensityAttr(842.0)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(-50, 0, 20))
    lamps = [dome, key]
    for i, origin in enumerate(layout["env_origins"]):
        lamp = UsdLux.RectLight.Define(stage, f"{root}/Fill_{i:02d}")
        lamp.CreateWidthAttr(3.0)
        lamp.CreateHeightAttr(3.0)
        lamp.CreateIntensityAttr(925.0)
        xyz = np.asarray(origin) + [0.0, -0.5, 3.8]
        UsdGeom.Xformable(lamp).AddTranslateOp().Set(Gf.Vec3d(*xyz))
        lamps.append(lamp)
    for lamp in lamps:
        lamp.CreateEnableColorTemperatureAttr(True)
        lamp.CreateColorTemperatureAttr(5500.0)
        UsdLux.LightAPI(lamp).GetShadowLinkCollectionAPI().CreateIncludeRootAttr(False)


def setup_gaussian_rendering(stage):
    """Load the installed NVIDIA renderer helper from the pinned Kit distribution."""
    from importlib.util import module_from_spec, spec_from_file_location

    path = (
        Path(os.environ["ISAAC_PATH"])
        / "exts/isaacsim.replicator.nurec_utils"
        / "isaacsim/replicator/nurec_utils/rendering_setup.py"
    )
    module_spec = spec_from_file_location("venue_rendering_setup", path.resolve(strict=True))
    module = module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.setup_for_rendering(stage)


def install_rectangular_layout(env, env_ids, *, origins):
    """Set the USD env roots and publish their identical clone positions before PhysX attaches."""
    from dataclasses import replace
    from pxr import Gf, UsdGeom
    import torch

    scene = env.scene
    plan = env.sim.get_clone_plan()
    positions = torch.as_tensor(origins, dtype=plan.positions.dtype, device=plan.positions.device)
    if positions.shape != plan.positions.shape or not torch.isfinite(positions).all():
        raise ValueError("registered origins differ from the scene clone count")
    if len(torch.unique(positions, dim=0)) != len(origins):
        raise ValueError("duplicate registered clone origins")
    for path, xyz in zip(scene.env_prim_paths, origins, strict=True):
        xform = UsdGeom.Xformable(scene.stage.GetPrimAtPath(path))
        attr = xform.GetPrim().GetAttribute("xformOp:translate")
        if not attr:
            xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        xform.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(*xyz))
    env.sim.set_clone_plan(replace(plan, positions=positions))
    xf = UsdGeom.XformCache()
    actual = [
        list(xf.GetLocalToWorldTransform(scene.stage.GetPrimAtPath(p)).ExtractTranslation())
        for p in scene.env_prim_paths
    ]
    np.testing.assert_allclose(
        actual, env.sim.get_clone_plan().positions.cpu().tolist(), atol=1e-5
    )


def attach_shared_venue(env, env_ids, *, layout):
    """Mount one physical and visual venue for all agents in the registered grid."""
    install_rectangular_layout(env, env_ids, origins=layout["env_origins"])
    stage = env.scene.stage
    root = env.cfg.asset_bindings["shared_venue"]["instance_path"]
    spec = venue_spec()
    embed(stage, root + "/Aligned", spec, placement(layout, spec.semantics["coordinate_frame"]), visual_only=False)
    for env_root in env.scene.env_prim_paths:
        _disable(stage.GetPrimAtPath(env_root), layout["workcell_lights_to_disable"])
    add_lighting(stage, root + "/Lighting", layout)
    setup_gaussian_rendering(stage)
