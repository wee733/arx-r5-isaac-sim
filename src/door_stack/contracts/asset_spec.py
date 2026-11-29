"""Read a portable asset package at its YAML boundary without importing Isaac."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AssetSpec:
    path: Path
    asset_id: str
    category: str
    entry_usd: Path
    entries: dict[str, Path]
    default_prim: str
    semantics: dict[str, Any]
    tunables: dict[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> AssetSpec:
        path = Path(path).resolve(strict=True)
        raw = yaml.safe_load(path.read_text())
        if raw["schema_version"] != "door-asset-spec/v1":
            raise ValueError(f"unsupported asset schema in {path}")
        asset = raw["asset"]
        entries = {k: cls.resolve_entry(path.parent, name) for k, name in asset.items() if k.endswith("_usd")}
        entry = entries["entry_usd"]
        prim = asset["default_prim"]
        if not isinstance(prim, str) or not prim.startswith("/") or prim.count("/") != 1 or len(prim) < 2:
            raise ValueError(f"expected absolute root prim path: {prim}")
        return cls(path, asset["id"], asset["category"], entry, entries, prim, raw["semantics"], raw["tunables"])

    @staticmethod
    def resolve_entry(root: Path, name: str) -> Path:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or ":" in str(relative):
            raise ValueError(f"asset entry must be package-relative: {relative}")
        entry = (root / relative).resolve(strict=True)
        if not entry.is_relative_to(root) or not entry.is_file():
            raise ValueError(f"USD entry escapes package or is not a file: {entry}")
        return entry
