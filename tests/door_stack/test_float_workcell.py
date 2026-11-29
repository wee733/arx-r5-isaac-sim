"""Verify canonical floating composition and pre-start rectangular clone publication."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_floating_assets_are_canonical_and_remove_fixed_mount():
    from pxr import Usd, UsdGeom, UsdPhysics
    from door_stack.sim.workcell_manifest import assemble_workcell, load_asset_manifest

    root = Path("assets").resolve()
    cfg = assemble_workcell(root / "workcells/floating/manifest.json", root, "b2arx")
    entries = load_asset_manifest(cfg)["assets"]
    assert Path(entries["robot"]["usd_path"]) == root / "b2arx_robot/interface.usda"
    assert Path(entries["door"]["usd_path"]) == root / "door/interface.usda"
    work = Usd.Stage.Open(entries["workcell"]["usd_path"])
    assert not work.GetPrimAtPath("/Asset/BaseSupport").IsActive()
    ground = Usd.Stage.Open(entries["ground"]["usd_path"])
    assert ground.GetDefaultPrim().IsA(UsdGeom.Xform)
    cube = ground.GetPrimAtPath("/Asset/geometry")
    assert cube.IsA(UsdGeom.Cube) and cube.HasAPI(UsdPhysics.CollisionAPI)


def test_prestartup_writes_both_cloneplan_and_root_transforms():
    torch = pytest.importorskip("torch")
    from pxr import Usd, UsdGeom
    from door_stack.sim.scenes.venue_3dgs import grid_layout, install_rectangular_layout

    @dataclass(frozen=True)
    class Plan:
        positions: torch.Tensor

    class Sim:
        def get_clone_plan(self):
            return self.plan
        def set_clone_plan(self, plan):
            self.plan = plan

    sim = Sim()
    sim.plan = Plan(torch.zeros((24, 3)))
    stage = Usd.Stage.CreateInMemory()
    roots = [f"/World/envs/env_{i}" for i in range(24)]
    for r in roots:
        UsdGeom.Xform.Define(stage, r).AddTranslateOp()
    env = SimpleNamespace(scene=SimpleNamespace(stage=stage, env_prim_paths=roots), sim=sim)
    layout = grid_layout()["env_origins"]
    install_rectangular_layout(env, None, origins=layout)
    np.testing.assert_allclose(sim.plan.positions.numpy(), layout, atol=1e-5)
    with pytest.raises(ValueError, match="duplicate"):
        install_rectangular_layout(env, None, origins=[layout[0]] * 24)
