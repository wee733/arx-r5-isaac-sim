# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0
"""Prepare portable, relocatable USD copies without starting Isaac Sim."""

from __future__ import annotations

from copy import deepcopy
from door_stack.contracts.asset_spec import AssetSpec
import json
from pathlib import Path


SCHEMA = "arx-autodata-assets-v1"


def load_asset_manifest(manifest: str | Path | dict) -> dict:
    """Resolve package-relative USD paths against the mounted manifest directory.

    An in-memory manifest returned by ``prepare_assets`` carries ``asset_root``.
    JSON deliberately omits that host path, so the whole package can be mounted
    at any container path. ``source_scene`` is provenance, never a runtime asset.
    """
    if isinstance(manifest, dict):
        result = deepcopy(manifest)
        root_value = result.get("asset_root")
        if root_value is None:
            raise ValueError("in-memory asset manifest requires asset_root")
        root = Path(root_value).resolve()
    else:
        path = Path(manifest).resolve()
        result = json.loads(path.read_text())
        root = path.parent
    if result.get("schema") != SCHEMA:
        raise ValueError(f"unsupported asset manifest schema: {result.get('schema')}")
    for entry in result.get("assets", {}).values():
        value = Path(entry["usd_path"])
        if (value.is_absolute() and not result.get("asset_paths_resolved")) or ".." in value.parts:
            raise ValueError("asset USD paths must be relative to the mounted manifest")
        path = (root / value).resolve()
        if not path.is_relative_to(root):
            raise ValueError("asset USD path escapes the mounted manifest")
        if not path.is_file():
            raise FileNotFoundError(path)
        entry["usd_path"] = str(path)
    result["asset_root"] = str(root)
    result["asset_paths_resolved"] = True
    return result


def assemble_workcell(manifest: Path, assets: Path, embodiment: str) -> dict:
    """Resolve canonical package entry points and the workcell's auxiliary geometry."""
    robot_asset = {"fixed": "arx_r5a", "b2arx": "b2arx_robot"}[embodiment]
    root = assets.resolve().parent
    spec = json.loads(manifest.read_text())
    packages = {"door": "door", "robot": robot_asset}
    for name, entry in spec["assets"].items():
        if name in packages:
            usd = AssetSpec.load(assets / packages[name] / "asset_spec.yaml").entry_usd
        else:
            usd = (manifest.parent / entry["usd_path"]).resolve(strict=True)
        entry["usd_path"] = str(usd.relative_to(root))
    spec["asset_root"] = str(root)
    return spec
