# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0
"""Resolve the declared workcell and asset packages before starting physics."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from door_stack.contracts.asset_spec import AssetSpec
from .asset_loader import bind_asset

SCHEMA = "door-workcell/v2"


def _read_manifest(path: Path) -> dict:
    raw = json.loads(path.read_text())
    if raw["schema"] != SCHEMA:
        raise ValueError(f"{path}: unsupported workcell schema {raw['schema']}")
    if raw["embodiment"] not in ("fixed", "b2arx"):
        raise ValueError(f"{path}: unsupported workcell embodiment {raw['embodiment']}")
    return raw


def _resolve_workcell(raw: dict, directory: Path, assets: Path) -> dict:
    from pxr import Sdf, Usd, UsdPhysics

    entries = raw["assets"]
    bindings = {}
    for name, entry in entries.items():
        instance = entry["instance_path"]
        if name != "ground" and not instance.startswith("{ENV_REGEX_NS}/"):
            raise ValueError(f"{name} must belong to its environment namespace")
        path = Sdf.Path(instance.replace("{ENV_REGEX_NS}", "/World/envs/env_0"))
        if not path.IsAbsoluteRootOrPrimPath() or path == Sdf.Path.absoluteRootPath:
            raise ValueError(f"invalid instance path for {name}: {instance!r}")
    for name, category in (("robot", "robot"), ("door", "articulated_door")):
        entry = entries[name]
        spec = AssetSpec.load(AssetSpec.resolve_entry(assets, entry["spec_path"]))
        bindings[name] = bind_asset(spec, entry["instance_path"], category)
        entry["usd_path"] = str(spec.entry_usd)
    if (raw["embodiment"] == "fixed") != bindings["robot"]["semantics"]["fixed_base"]:
        raise ValueError("workcell embodiment and robot fixed_base disagree")
    for name in ("workcell", "ground"):
        entry = entries[name]
        entry["usd_path"] = str(AssetSpec.resolve_entry(directory, entry["usd_path"]))
    ground = entries["ground"]
    stage = Usd.Stage.Open(ground["usd_path"])
    root = stage.GetDefaultPrim()
    collider_path = Sdf.Path(ground["collision_prim"])
    collider = root.GetPrimAtPath(collider_path)
    if (collider_path.IsAbsolutePath() or ".." in ground["collision_prim"].split("/")
            or not collider or not collider.HasAPI(UsdPhysics.CollisionAPI)):
        raise ValueError(f"invalid ground collision prim: {ground['collision_prim']}")
    if raw["embodiment"] == "b2arx":
        name = raw["paired_standing_reset"]["reference_workcell"]
        reference = _read_manifest(AssetSpec.resolve_entry(assets, name))
        source = reference["assets"]["robot"]
        spec = AssetSpec.load(AssetSpec.resolve_entry(assets, source["spec_path"]))
        if reference["embodiment"] != "fixed" or not spec.semantics["fixed_base"]:
            raise ValueError("paired standing reset requires a fixed reference robot")
        bindings["reference_robot"] = bind_asset(spec, source["instance_path"], "robot")
    raw.update(bindings=bindings, asset_root=str(assets.parent))
    return raw


def load_asset_manifest(manifest: str | Path | dict) -> dict:
    if isinstance(manifest, dict):
        # Callers can adjust a resolved instance pose before registering the environment.
        return deepcopy(manifest)
    path = Path(manifest).resolve(strict=True)
    raw = _read_manifest(path)
    assets = (path.parent / raw["asset_catalog_root"]).resolve(strict=True)
    return _resolve_workcell(raw, path.parent, assets)


def assemble_workcell(manifest: Path, assets: Path, embodiment: str) -> dict:
    path = manifest.resolve(strict=True)
    raw = _read_manifest(path)
    if raw["embodiment"] != embodiment:
        raise ValueError(f"{path}: expected embodiment {embodiment}, found {raw['embodiment']}")
    return _resolve_workcell(raw, path.parent, assets.resolve(strict=True))
