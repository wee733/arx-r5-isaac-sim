"""Independent constant-effort PhysX fixture for the round-knob asset."""
import argparse
import json
import math
from pathlib import Path


def evaluate(samples, thresholds):
    """Qualify events from post-step DOFs. Each phase must satisfy its own gate."""
    import numpy as np
    groups = {phase: np.asarray([s[2:] for s in samples if s[1] == phase])
              for phase in ("settle", "locked_pull", "turn", "pull_open")}
    for phase, values in groups.items():
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError(f"missing or non-finite PhysX samples in {phase}")
    closed = groups["locked_pull"]
    turned = groups["turn"]
    opened = groups["pull_open"]
    # Measure the final 100 ms at the end of the turn to reject transient crossings.
    dwell = turned[-12:]
    checks = {
        "locked_under_pull": bool(np.max(np.abs(closed[:, 0])) < 1.0),
        "latch_stayed_engaged": bool(np.max(closed[:, 2]) < 0.001),
        "handle_turned": bool(np.min(dwell[:, 1]) >= thresholds["unlock_actuator_angle_deg"]),
        "latch_retracted": bool(np.min(dwell[:, 2]) >= thresholds["unlock_latch_retract_m"]),
        "opened_under_same_pull": bool(np.max(opened[:, 0]) > thresholds["open_hinge_angle_deg"]),
    }
    return {
        "passed": all(checks.values()), "checks": checks,
        "locked_peak_hinge_deg": float(np.max(np.abs(closed[:, 0]))),
        "turn_final_handle_deg": float(turned[-1, 1]),
        "turn_final_latch_m": float(turned[-1, 2]),
        "open_peak_hinge_deg": float(np.max(opened[:, 0])),
    }


def simulate(spec):
    import numpy as np
    import omni.physics.tensors as tensors
    from omni.physx import get_physx_simulation_interface
    from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils, PhysxSchema

    from door_stack.sim.asset_loader import bind_asset
    from door_stack.sim.asset_queries import door_state_names

    instance_path = "/World/Fixture"
    binding = bind_asset(spec, instance_path, "articulated_door")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    scene = UsdPhysics.Scene.Define(stage, "/PhysicsScene")
    PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateEnableGPUDynamicsAttr(False)
    # Reference through a different root. Internal joint relationships must remap.
    instance = UsdGeom.Xform.Define(stage, instance_path)
    instance.GetPrim().GetReferences().AddReference(str(spec.entry_usd))
    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage).ToLongInt()
    engine = get_physx_simulation_interface()
    engine.attach_stage(stage_id)
    # The initial physics step inserts cooked articulation shapes into the scene.
    engine.simulate(1 / 120, 0.0)
    engine.fetch_results()
    sim = tensors.create_simulation_view("numpy", stage_id)
    root, = [p for p in Usd.PrimRange(instance.GetPrim()) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    door = sim.create_articulation_view(str(root.GetPath()))
    if door.count != 1:
        raise RuntimeError(f"expected one door articulation, found {door.count}")
    names = list(door.shared_metatype.dof_names)
    dofs = [names.index(name) for name in door_state_names({"door": binding})]
    env_index = np.array([0], dtype=np.uint32)
    efforts = np.zeros((1, len(names)), dtype=np.float32)
    # First and last phases use identical hinge torque. A zero latch effort leaves
    # its motion entirely to the native Mimic constraint and strike collision.
    phases = [("settle", 60, 0.0, 0.0), ("locked_pull", 180, 1.0, 0.0),
              ("turn", 120, 0.0, 0.8), ("pull_open", 240, 1.0, 0.8)]
    rows = []
    for phase, steps, hinge_torque, knob_torque in phases:
        for _ in range(steps):
            efforts[0, dofs[:2]] = hinge_torque, knob_torque
            door.set_dof_actuation_forces(efforts, env_index)
            engine.simulate(1 / 120, (len(rows) + 1) / 120)
            engine.fetch_results()
            hinge, knob, latch = door.get_dof_positions()[0, dofs]
            rows.append([(len(rows) + 1) / 120, phase, math.degrees(hinge), math.degrees(knob), float(latch)])
    del door, sim
    engine.detach_stage()
    cache.Erase(stage)
    return {"engine": "PhysX", "dt_s": 1 / 120, "unforced_initialization_steps": 1, "asset": str(spec.entry_usd),
            "dof_names": names, "phases_name_steps_hinge_Nm_knob_Nm": phases,
            "columns": ["time_s", "phase", "hinge_deg", "handle_deg", "latch_m"],
            **evaluate(rows, spec.semantics["acceptance_semantics"]), "samples": rows}


def main():
    from door_stack.contracts.asset_spec import AssetSpec

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experience", required=True, type=Path)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    spec = AssetSpec.load(args.spec)
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "hide_ui": True}, experience=str(args.experience.resolve(strict=True)))
    exit_code = 1
    try:
        result = simulate(spec)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        if not result["passed"]:
            raise RuntimeError(f"door mechanism failed: {result['checks']}")
        exit_code = 0
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close(exit_code=exit_code)


if __name__ == "__main__":
    main()
