#!/usr/bin/env python3
# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""Author an ARX door workcell and an episode placement manifest, offline."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from arx_door.scene.workcell import sample_base_pose  # noqa: E402

from door_stack.contracts.asset_spec import AssetSpec


def set_pose(prim, xyz, xyzw=(0.0, 0.0, 0.0, 1.0)):
    """Replace a placement transform, explicitly eliminating the old base tilt."""
    from pxr import Gf, UsdGeom
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp(opSuffix='doorPlacement').Set(Gf.Vec3d(*xyz))
    xform.AddOrientOp(opSuffix='doorPlacement').Set(
        Gf.Quatf(xyzw[3], Gf.Vec3f(*xyzw[:3])))


def box(stage, path, size, center, color):
    """Create a static collision box in metres."""
    from pxr import Gf, UsdGeom, UsdPhysics
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def author(args):
    """Keep the robot's internal mesh references and compose the local door asset."""
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics
    config = yaml.safe_load(args.config.read_text())
    if config.pop('schema_version') != 1:
        raise ValueError('unsupported door scene schema')
    handle_path = config.pop('handle_reference_prim')
    if args.yaw_mode:
        config['yaw_mode'] = args.yaw_mode
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    stage = Usd.Stage.CreateNew(str(output))
    world = UsdGeom.Xform.Define(stage, '/World')
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.Scene.Define(stage, '/World/PhysicsScene')
    for prim, directory in (('/R5a', 'arx_r5a'), ('/World/Door', 'door')):
        asset = AssetSpec.load(ROOT / 'assets' / directory / 'asset_spec.yaml')
        UsdGeom.Xform.Define(stage, prim).GetPrim().GetReferences().AddReference(
            os.path.relpath(asset.entry_usd, output.parent))
    reference = stage.GetPrimAtPath(handle_path)
    if not reference:
        raise ValueError(f'handle reference is missing: {handle_path}')
    handle = tuple(UsdGeom.XformCache().GetLocalToWorldTransform(reference).ExtractTranslation())
    pose = sample_base_pose(
        handle, **config, seed=args.seed, episode_index=args.episode_index,
        angle_deg=args.angle_deg)
    set_pose(stage.GetPrimAtPath('/R5a'), pose.position, pose.quaternion_xyzw)
    box(stage, '/World/Ground', (5.0, 5.0, 0.10), (0, 0, -0.05), (0.23, 0.25, 0.27))
    # A neutral mounting pedestal, not a model of the user's unmeasured carrier.
    x, y, z = pose.position
    box(stage, '/World/BaseSupport', (0.20, 0.20, z), (x, y, z / 2), (0.15, 0.18, 0.22))
    light = UsdLux.DomeLight.Define(stage, '/World/EnvironmentLight')
    light.CreateIntensityAttr(700)
    # Guides have no collision and can be hidden via the guide purpose toggle.
    points = [sample_base_pose(handle, **config, angle_deg=-config['half_angle_deg']
              + 2 * config['half_angle_deg'] * i / 60).position for i in range(61)]
    arc = UsdGeom.BasisCurves.Define(stage, '/World/PlacementArc')
    arc.CreateTypeAttr('linear')
    arc.CreateCurveVertexCountsAttr([len(points)])
    arc.CreatePointsAttr([Gf.Vec3f(px, py, 0.005) for px, py, _ in points])
    arc.CreateWidthsAttr([0.006])
    arc.SetWidthsInterpolation('constant')
    arc.CreateDisplayColorAttr([Gf.Vec3f(0.15, 0.8, 0.4)])
    arc.CreatePurposeAttr(UsdGeom.Tokens.guide)
    camera = UsdGeom.Camera.Define(stage, '/World/OverviewCamera')
    view = Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(2.2, -3.1, 2.1), Gf.Vec3d(0, -0.35, 0.95), Gf.Vec3d(0, 0, 1))
    camera.AddTransformOp().Set(view.GetInverse())
    camera.CreateFocalLengthAttr(30)
    manifest = {
        'schema_version': 1, 'seed': args.seed, 'episode_index': args.episode_index,
        'world_frame': 'world', 'base_frame': 'base_link',
        'handle_reference_prim': handle_path, 'handle_world_xyz': handle,
        'placement': asdict(pose), 'config': config,
        'assumptions': ['handle height 0.928 m from existing asset; measurement pending',
                        'base_link origin is the installation plane',
                        'base stationary during each episode; randomized between episodes'],
    }
    stage.GetRootLayer().customLayerData = {'doorPlacementManifest': json.dumps(manifest)}
    stage.GetRootLayer().Save()
    output.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'scene': str(output), **manifest}, indent=2))


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/scene/door_scene.yaml')
    parser.add_argument('--output', type=Path, default=ROOT / 'generated/door/scene.usd')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--episode-index', type=int, default=0)
    parser.add_argument('--angle-deg', type=float, help='Explicit angle within the configured arc')
    parser.add_argument('--yaw-mode', choices=['face_handle', 'fixed'])
    author(parser.parse_args())


if __name__ == '__main__':
    main()
