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


@pytest.mark.parametrize("offset", [[0, 0, 0], [0.05, -0.02, 10]])
def test_floating_chassis_is_placed_at_the_fixed_installation_xy_and_yaw(offset):
    from door_stack.sim.floating import station_poses
    from door_stack.sim.workcell_manifest import assemble_workcell

    root = Path("assets").resolve()
    manifest = assemble_workcell(root / "workcells/floating/manifest.json", root, "b2arx")
    desired, chassis = station_poses(root, manifest, offset)
    root_from_mount = np.eye(4)
    root_from_mount[:3, 3] = [0.22, 0, 0.1]  # B2's r5_to_b2 joint in the canonical URDF
    nominal_mount = chassis @ root_from_mount
    measured = manifest["paired_standing_reset"]["measured_horizontal_settling_shift_m"]
    nominal_mount[:2, 3] += desired[:2, :2] @ measured
    np.testing.assert_allclose(nominal_mount[:2], desired[:2], atol=1e-7)
    assert chassis[2, 3] == manifest["assets"]["robot"]["initial_pose"]["position"][2]


def test_floating_support_latches_first_unsafe_physics_tick():
    from collections import defaultdict
    from door_stack.sim.floating import FloatingStep
    from door_stack.sim.b2arx_stability import Stability, THRESHOLDS

    forces = np.array([[0.0, 0.0, 40.0]] * 4)
    zero = np.zeros((1, 3))
    row = dict(
        root_state=np.array([0.0, 0.0, 0.6, 0.0, 0.0, 0.0, 1.0]),
        joint_pos=np.zeros(6),
        joint_vel=np.zeros(6),
        applied_torque=np.zeros(6),
        feet_position=np.zeros((4, 3)),
        foot_force=forces.copy(),
        foot_ground_force=forces.copy(),
        body_force=zero.copy(),
        leg_force=zero.copy(),
    )
    monitor = object.__new__(Stability)
    keys = (set(THRESHOLDS) - {"joint_limit_tolerance_rad", "effort_tolerance_nm"}) | {
        "joint_limit_violation_rad",
        "effort_limit_violation_nm",
    }
    monitor.extrema = {k: np.inf if k.startswith("min_") else 0.0 for k in keys}
    monitor.count, monitor.arm, monitor.failures = 0, list(range(6)), set()
    monitor.limits = np.tile([-3.0, 3.0], (6, 1))
    monitor.effort_limits = np.ones(6)
    monitor.reference = {k: v.copy() for k, v in row.items()}
    monitor.snapshot = lambda: {k: v.copy() for k, v in row.items()}
    step = object.__new__(FloatingStep)
    step.stability, step.trace, step.first_support_failure = monitor, defaultdict(list), None
    step._sample(1, {})
    row["feet_position"][0, 0] = THRESHOLDS["max_foot_slip_m"] + 0.001
    step._sample(2, {})
    row["feet_position"][0, 0] = 0.0
    step._sample(3, {})
    assert monitor.count == 3 and not monitor.summary()["accepted"]
    assert step.first_support_failure == {"tick": 2, "reasons": ["max_foot_slip_m"]}
    assert step.trace["feet_position"][1][0, 0] > step.trace["feet_position"][2][0, 0]
