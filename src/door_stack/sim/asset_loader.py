"""Compose or reference the entry declared by the asset owner."""
from __future__ import annotations

from pxr import Usd

from door_stack.contracts.asset_spec import AssetSpec


def open_asset(spec: AssetSpec) -> Usd.Stage:
    stage = Usd.Stage.Open(str(spec.entry_usd), Usd.Stage.LoadAll)
    prim = stage.GetDefaultPrim()
    if not prim or str(prim.GetPath()) != spec.default_prim:
        raise ValueError(f"{spec.entry_usd}: expected defaultPrim {spec.default_prim}")
    errors = stage.GetCompositionErrors()
    if errors:
        raise ValueError(f"{spec.entry_usd}: {'; '.join(map(str, errors))}")
    return stage
