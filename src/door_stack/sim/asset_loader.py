"""Compose or reference the entry declared by the asset owner."""
from __future__ import annotations

from collections import Counter
import re
from typing import TYPE_CHECKING

from door_stack.contracts.asset_spec import AssetSpec

if TYPE_CHECKING:
    from pxr import Usd


def open_asset(spec: AssetSpec) -> Usd.Stage:
    from pxr import Usd

    stage = Usd.Stage.Open(str(spec.entry_usd), Usd.Stage.LoadAll)
    prim = stage.GetDefaultPrim()
    if not prim or str(prim.GetPath()) != spec.default_prim:
        raise ValueError(f"{spec.entry_usd}: expected defaultPrim {spec.default_prim}")
    errors = stage.GetCompositionErrors()
    if errors:
        raise ValueError(f"{spec.entry_usd}: {'; '.join(map(str, errors))}")
    return stage


def bind_asset(spec: AssetSpec, instance_path: str, category: str) -> dict:
    """Resolve physical roles against the composed USD before constructing an Arena config."""
    from pxr import Sdf, Usd, UsdPhysics
    import numpy as np

    if spec.category != category:
        raise ValueError(f"{spec.path}: expected a {category} asset")
    stage = open_asset(spec)
    root = stage.GetDefaultPrim()
    semantics = spec.semantics
    body_counts = Counter(p.GetName() for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI))
    joint_counts = Counter(p.GetName() for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.Joint))

    def prim(path):
        rel = Sdf.Path(path)
        if not rel.IsPrimPath() or rel.IsAbsolutePath() or ".." in path.split("/"):
            raise ValueError(f"{spec.path}: expected an instance-relative prim, got {path!r}")
        result = root.GetPrimAtPath(rel)
        if not result:
            raise ValueError(f"{spec.path}: missing semantic prim {path!r}")
        return result

    def body(path):
        p = prim(path)
        if not p.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"{p.GetPath()}: expected a rigid body")
        if body_counts[p.GetName()] != 1:
            raise ValueError(f"{p.GetPath()}: ambiguous native body name")
        return p.GetName()

    def joint(path):
        p = prim(path)
        if not p.IsA(UsdPhysics.Joint):
            raise ValueError(f"{p.GetPath()}: expected a joint")
        if joint_counts[p.GetName()] != 1:
            raise ValueError(f"{p.GetPath()}: ambiguous native joint name")
        return p.GetName()

    frames = semantics["frames"]
    for value in frames.values():
        if isinstance(value, str):
            prim(value)
    groups = {role: [body(path) for path in paths] for role, paths in semantics["contact_groups"].items()}
    paths = semantics["joints"]
    if category == "robot":
        arm, fingers = paths["arm"], paths["fingers"]
        if len(arm) != 6 or len(fingers) != 2 or len(groups["arm_chain"]) != 6 or len(groups["grasp_bodies"]) != 2:
            raise ValueError(f"{spec.path}: ARX requires six arm and two finger joints and bodies")
        bodies = {role: body(frames[role]) for role in ("arm_mount", "end_effector")}
        groups["arm_bodies"] = groups["arm_contact_extra"] + groups["arm_chain"]
        joints = {"arm": [joint(p) for p in arm], "fingers": [joint(p) for p in fingers]}
        if not (set(semantics["passive_joints"]) <= set(fingers)):
            raise ValueError(f"{spec.path}: passive joints must be declared finger joints")
        if semantics["fixed_base"]:
            files = ("urdf", "xrdf")
        else:
            files = ("urdf",)
            bodies["chassis"] = body(frames["chassis"])
            bodies["tool_frame"] = body(frames["tool_frame"])
            joints["legs"] = [joint(p) for p in paths["legs"]]
            if (len(joints["legs"]) != 12 or len(groups["feet"]) != 4
                    or not groups["leg_bodies"] or not groups["chassis_bodies"]):
                raise ValueError(f"{spec.path}: invalid quadruped support bindings")
        planning = {name: str(AssetSpec.resolve_entry(spec.path.parent, semantics["planning_files"][name]))
                    for name in files}
        if not prim(semantics["articulation_root"]).HasAPI(UsdPhysics.ArticulationRootAPI):
            raise ValueError(f"{spec.path}: invalid articulation root")
    else:
        (panel,), (handle,), (base,) = (groups[k] for k in ("panel_bodies", "grasp_bodies", "frame_bodies"))
        bodies = {"panel": panel, "handle": handle, "root": base}
        joints = {k: joint(paths[k]) for k in ("hinge", "actuator", "latch")}
        for role in ("hinge_origin", "grasp_target"):
            prim(frames[role])
        if prim(frames["grasp_target"]).GetParent() != prim(semantics["contact_groups"]["grasp_bodies"][0]):
            raise ValueError(f"{spec.path}: grasp_target must be a child of the grasp body")
        box = semantics["panel_box"]
        center, half = (np.asarray(box[key], dtype=float) for key in ("center_m", "half_size_m"))
        if center.shape != (3,) or half.shape != (3,) or not np.isfinite([center, half]).all() or not (half > 0).all():
            raise ValueError(f"{spec.path}: invalid panel collision box")
        planning = {}
    names = [name for value in joints.values() for name in ([value] if isinstance(value, str) else value)]
    if len(set(names)) != len(names) or any(len(set(v)) != len(v) for v in groups.values()):
        raise ValueError(f"{spec.path}: duplicate physical binding in joints or contact groups")
    return dict(instance_path=instance_path, spec_path=str(spec.path), semantics=semantics, tunables=spec.tunables,
                joints=joints, bodies=bodies, contact_groups=groups, planning=planning)


def sensor_group_path(robot: dict, role: str) -> str:
    """Lab matches the leaf regex among rigid bodies under this robot's instance."""
    names = robot["contact_groups"][role]
    return robot["instance_path"] + "/(" + "|".join(re.escape(name) for name in names) + ")"


def sensor_mount_path(camera: dict, robot: dict) -> str:
    from pxr import Sdf

    parent = camera["parent_frame"]
    name = camera["instance_name"]
    if not Sdf.Path.IsValidIdentifier(name):
        raise ValueError(f"invalid camera instance name {name!r}")
    namespace = robot["instance_path"].split("/", 1)[0]
    if parent != "environment":
        namespace = robot["instance_path"] + "/" + robot["semantics"]["frames"][parent]
    return namespace + "/" + name
