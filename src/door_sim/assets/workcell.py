"""Load physical roles from the layered asset packages at the workcell boundary."""
import json
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


def read_yaml(path):
    return yaml.safe_load(path.read_text())


def load_workcell():
    config = read_yaml(ROOT / "configs/workcell/fixed.yaml")
    manifest = ROOT / config["manifest"]
    if not math.isfinite(config["max_joint_lead_rad"]) or config["max_joint_lead_rad"] <= 0:
        raise ValueError("max_joint_lead_rad must be finite and positive")
    workcell = json.loads(manifest.read_text())
    assets = (manifest.parent / workcell["asset_catalog_root"]).resolve()
    for name in ("robot", "door"):
        entry = workcell["assets"][name]
        spec = assets / entry["spec_path"]
        package = read_yaml(spec)
        entry["usd"] = str((spec.parent / package["asset"]["entry_usd"]).resolve(strict=True))
        entry["semantics"] = package["semantics"]
        entry["directory"] = spec.parent
    for name in ("ground", "workcell"):
        entry = workcell["assets"][name]
        entry["usd"] = str((manifest.parent / entry["usd_path"]).resolve(strict=True))
    if config["physics_hz"] != 120 or config["policy_hz"] != 30 or config["ik_smoothing_s"] <= 0:
        raise ValueError("expected 120 Hz physics, 30 Hz control and a positive IK time constant")
    return config, workcell


def mount_venue(stage, path, asset_directory, transform):
    from pxr import Gf, UsdGeom
    spec = read_yaml(ROOT / "assets/wurenyuan_asset_spec.yaml")
    prim = UsdGeom.Xform.Define(stage, path)
    prim.GetPrim().GetReferences().AddReference(str((asset_directory / spec["asset"]["entry_usd"]).resolve(strict=True)))
    prim.MakeMatrixXform().Set(Gf.Matrix4d(transform.T.tolist()))
    for child in spec["semantics"]["standalone_prims"]:
        prim.GetPrim().GetPrimAtPath(child).SetActive(False)
    return prim
