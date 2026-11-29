"""Check package dependencies, semantic bindings and independent CPU PhysX poses."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

from door_stack.contracts.asset_spec import AssetSpec


def check_robot_drives(root, bindings, passive_joints):
    from pxr import UsdPhysics

    joint_paths = {path for paths in bindings.values() for path in ([paths] if isinstance(paths, str) else paths)}
    if not set(passive_joints) <= joint_paths:
        raise ValueError(f"{root.GetPath()}: passive joint missing from joint bindings")
    for paths in bindings.values():
        for path in [paths] if isinstance(paths, str) else paths:
            joint = root.GetPrimAtPath(path)
            if path in passive_joints:
                continue
            name = "angular" if joint.IsA(UsdPhysics.RevoluteJoint) else "linear"
            drive = UsdPhysics.DriveAPI(joint, name)
            if not drive:
                raise ValueError(f"{joint.GetPath()}: missing positive-gain drive")
            for attr in (drive.GetStiffnessAttr(), drive.GetDampingAttr()):
                gain = attr.Get()
                if gain is None or not math.isfinite(gain) or gain <= 0:
                    raise ValueError(f"{attr.GetPath()}: invalid active drive gain {gain}")


def inspect_asset(spec: AssetSpec, mdl_library: Path):
    from pxr import Ar, Usd, UsdGeom, UsdPhysics, UsdUtils
    from door_stack.sim.asset_loader import open_asset

    ctx = Ar.DefaultResolverContext([str(mdl_library.resolve(strict=True))])
    with Ar.ResolverContextBinder(ctx):
        stage = open_asset(spec)
        layers, resources, unresolved = UsdUtils.ComputeAllDependencies(str(spec.entry_usd))
        # Kit resolves bare MDL module names through its MDL search path, independently of Ar.
        for resource in unresolved:
            if Path(resource).name != resource or Path(resource).suffix != ".mdl":
                raise ValueError(f"unresolved external dependency: {resource}")
            module = (mdl_library / resource).resolve(strict=True)
            if not module.is_file():
                raise ValueError(f"invalid MDL module: {module}")
            resources.append(str(module))
        for layer in layers:
            for group in UsdUtils.ExtractExternalReferences(layer.identifier):
                for path in group:
                    if Path(path).is_absolute() or ":" in path:
                        raise ValueError(f"{layer.identifier}: nonrelative asset {path}")
        for item in [layer.realPath for layer in layers] + list(resources):
            resolved = Path(
                Ar.SplitPackageRelativePathOuter(item)[0]
                if Ar.IsPackageRelativePath(item)
                else item
            ).resolve()
            if not (
                resolved.is_relative_to(spec.path.parent)
                or (resolved.suffix == ".mdl" and resolved.is_relative_to(mdl_library.resolve()))
            ):
                raise ValueError(f"resolved asset outside package: {item}")

        prims = list(stage.Traverse(Usd.TraverseInstanceProxies()))
        for prim in prims:
            for prop in prim.GetAuthoredProperties():
                targets = (
                    prop.GetTargets()
                    if isinstance(prop, Usd.Relationship)
                    else prop.GetConnections()
                )
                for target in targets:
                    if not stage.GetObjectAtPath(target):
                        raise ValueError(f"{prop.GetPath()}: missing target {target}")

        root = stage.GetDefaultPrim()
        for frame in spec.semantics["frames"].values():
            if isinstance(frame, str) and not root.GetPrimAtPath(frame):
                raise ValueError(f"invalid frame {frame}")
        for bodies in spec.semantics["contact_groups"].values():
            for body in bodies:
                if not root.GetPrimAtPath(body):
                    raise ValueError(f"invalid body {body}")
        if spec.category in ("articulated_door", "robot"):
            for binding in spec.semantics["joints"].values():
                for path in [binding] if isinstance(binding, str) else binding:
                    joint = root.GetPrimAtPath(path)
                    if not joint or not joint.IsA(UsdPhysics.Joint):
                        raise ValueError(f"invalid joint {path}")
        if spec.category == "robot":
            check_robot_drives(root, spec.semantics["joints"], spec.semantics["passive_joints"])
        if spec.category == "venue":
            for name in spec.semantics["standalone_prims"]:
                child = root.GetPrimAtPath(name)
                if not child or not child.IsDefined():
                    raise ValueError(f"{root.GetPath()}: missing standalone venue prim {name}")
        if UsdGeom.GetStageUpAxis(stage) != "Z" or UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
            raise ValueError("asset units must be metres with Z up")
        bodies = [str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        collisions = sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in prims)
        if not bodies or not collisions:
            raise ValueError("missing physics bodies or collision shapes")
        return stage, dict(
            layers=len(layers),
            resolved_resources=len(resources),
            prims=len(prims),
            rigid_bodies=bodies,
            collisions=collisions,
        )


def step_asset(stage, bodies, steps):
    import omni.physx
    from pxr import PhysxSchema, UsdPhysics, UsdUtils

    stage.SetEditTarget(stage.GetSessionLayer())
    scenes = [UsdPhysics.Scene(p) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if len(scenes) > 1:
        raise ValueError(f"asset supplies multiple physics scenes: {scenes}")
    scene = scenes[0] if scenes else UsdPhysics.Scene.Define(stage, "/ValidationScene")
    physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    physx_scene.CreateEnableGPUDynamicsAttr(False)
    physx_scene.CreateBroadphaseTypeAttr("MBP")
    physx_scene.CreateTimeStepsPerSecondAttr(120)

    interface = omni.physx.get_physx_simulation_interface()
    physx = omni.physx.get_physx_interface()
    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage)
    interface.attach_stage(stage_id.ToLongInt())
    observed = {}
    try:
        for step in range(steps):
            interface.simulate(1 / 120, step / 120)
            interface.fetch_results()
            for name in bodies:
                pose = physx.get_rigidbody_transformation(name)
                if not pose["ret_val"]:
                    raise RuntimeError(f"PhysX did not instantiate {name}")
                xyz, quat = list(pose["position"]), list(pose["rotation"])
                if (
                    not all(math.isfinite(x) for x in xyz + quat)
                    or abs(sum(x * x for x in quat) - 1) > 1e-3
                ):
                    raise ValueError(f"{name}: invalid PhysX pose at step {step + 1}")
                observed[name] = xyz + quat
    finally:
        interface.detach_stage()
        cache.Erase(stage_id)
    return dict(backend="PhysX CPU", physics_hz=120, steps=steps, poses_xyzw=observed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specs", type=Path, nargs="+")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--usd-only", action="store_true")
    parser.add_argument("--mdl-library", type=Path, help="Isaac Sim kit/mdl/core/Base")
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    kit = Path(os.environ["ISAAC_PATH"]) if "ISAAC_PATH" in os.environ else None
    if args.mdl_library is None and kit is None:
        parser.error("set ISAAC_PATH or pass --mdl-library")
    mdl = args.mdl_library if args.mdl_library is not None else kit / "kit/mdl/core/Base"
    app = None
    if not args.usd_only:
        if kit is None:
            parser.error("run physics validation with Isaac Sim python.sh")
        from isaacsim import SimulationApp

        sys.argv[1:] = []
        app = SimulationApp(
            {
                "headless": True,
                "create_new_stage": False,
                "multi_gpu": False,
                "disable_viewport_updates": True,
                "extra_args": [
                    "--ext-folder",
                    str(kit / "exts"),
                    "--ext-folder",
                    str(kit / "extscache"),
                    "--enable",
                    "omni.usd",
                    "--enable",
                    "omni.kit.usd.layers",
                    "--enable",
                    "omni.kit.loop-isaac",
                    "--enable",
                    "omni.physx",
                    "--/app/renderer/enabled=false",
                    "--/app/window/enabled=false",
                ],
            },
            experience=str(kit / "kit/apps/omni.app.empty.kit"),
        )
    records = []
    try:
        for path in args.specs:
            spec = AssetSpec.load(path)
            stage, audit = inspect_asset(spec, mdl)
            record = {"id": spec.asset_id, "entry": str(spec.entry_usd), **audit}
            if not args.usd_only:
                record["physics"] = step_asset(stage, audit["rigid_bodies"], args.steps)
            records.append(record)
        args.report.write_text(json.dumps({"assets": records}, indent=2, allow_nan=False) + "\n")
    except Exception:
        if app:
            traceback.print_exc()
            app.close(exit_code=1)
        raise
    if app:
        app.close()
