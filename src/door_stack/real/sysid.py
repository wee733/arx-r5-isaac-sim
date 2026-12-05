"""Check the effective position response of the fixed arm against post-EMA captures."""

import argparse
import json
from pathlib import Path
import numpy as np
import yaml


def load_capture(path):
    meta = yaml.safe_load(path.with_suffix(".csv.meta.yaml").read_text())
    if (
        meta["set_target_hz"],
        meta["ema_rate_hz"],
        meta["ema_alpha"],
        meta["control_rate_hz"],
    ) != (50, 1000, 0.05, 100):
        raise ValueError(f"unexpected acquisition chain in {path}")
    data = np.genfromtxt(path, delimiter=",", names=True)
    t = data["t"]
    if (
        len(t) != meta["n_rows"]
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or np.max(np.diff(t)) > 0.030
    ):
        raise ValueError(f"stale, missing or nonmonotonic timestamps in {path}")
    cmd, actual = [
        np.column_stack([data[f"{key}{i}"] for i in range(6)])
        for key in ("q_cmd_smooth", "q_real")
    ]
    if not np.isfinite([cmd, actual]).all():
        raise ValueError(f"nonfinite command/position in {path}")
    return meta, t - t[0], cmd, actual


def replay(captures, usd, output):
    import omni.physics.tensors as tensors
    from omni.physx import get_physx_simulation_interface
    from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils, PhysxSchema

    from door_stack.contracts.asset_spec import AssetSpec
    from door_stack.sim.asset_loader import bind_asset

    spec = AssetSpec.load(usd.parent / "asset_spec.yaml")
    if usd.resolve(strict=True) != spec.entry_usd:
        raise ValueError(f"{usd} differs from the declared asset entry {spec.entry_usd}")
    binding = bind_asset(spec, "/Robot", "robot")
    if not spec.semantics["fixed_base"]:
        raise ValueError("position-response identification requires a fixed-base arm")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    scene = UsdPhysics.Scene.Define(stage, "/Physics")
    px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    px.CreateEnableGPUDynamicsAttr(False)
    px.CreateTimeStepsPerSecondAttr(120)
    px.CreateSolverTypeAttr("TGS")
    px.CreateEnableCCDAttr(True)
    instance = UsdGeom.Xform.Define(stage, "/Robot")
    instance.GetPrim().GetReferences().AddReference(str(spec.entry_usd))
    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage).ToLongInt()
    engine = get_physx_simulation_interface()
    engine.attach_stage(stage_id)
    dt = 1 / 120
    engine.simulate(dt, 0.0)
    engine.fetch_results()
    sim = tensors.create_simulation_view("numpy", stage_id)
    (root,) = [
        p for p in Usd.PrimRange(instance.GetPrim()) if p.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]
    robot = sim.create_articulation_view(str(root.GetPath()))
    names = list(robot.shared_metatype.dof_names)
    ids = np.array([names.index(name) for name in binding["joints"]["arm"]])
    index = np.array([0], np.uint32)
    steps = 1
    rows = []
    for path in captures:
        meta, t, cmd, actual = load_capture(path)
        j = meta["active_joint"]
        q = robot.get_dof_positions().copy()
        q[0, ids] = actual[0]
        robot.set_dof_positions(q, index)
        robot.set_dof_velocities(q * 0, index)
        times = np.arange(1, int(t[-1] * 120) + 1) * dt
        # Hold the most recently logged post-EMA sample, never look ahead.
        targets = cmd[np.searchsorted(t, times - dt, side="right") - 1]
        measured = np.interp(times, t, actual[:, j])
        response = np.empty_like(times)
        for k, command in enumerate(targets):
            q[0, ids] = command
            robot.set_dof_position_targets(q, index)
            engine.simulate(dt, steps * dt)
            engine.fetch_results()
            steps += 1
            response[k] = robot.get_dof_positions()[0, ids[j]]
        if not np.isfinite(response).all():
            raise ValueError(f"PhysX returned nonfinite DOF state for {path}")
        run = path.parent.parent.name
        filename = f"{run}-{path.stem}.npz"
        np.savez_compressed(
            output / filename, t=times, post_ema=targets[:, j], real=measured, physx=response
        )
        rows.append(
            dict(
                capture=f"{run}/csv/{path.name}",
                profile=meta["profile"],
                joint=j,
                role="fit" if run == "20260605_001412" else "validation",
                samples=len(response),
                trace=filename,
            )
        )
    del robot, sim
    engine.detach_stage()
    cache.Erase(stage)
    return rows


def score(rows, output):
    delays = {}
    for row in rows:
        # For each joint fit ONLY a nonnegative effective latency on its first chirp run.
        with np.load(output / row["trace"]) as data:
            if row["role"] != "fit":
                continue
            t, real, simulated = data["t"], data["real"], data["physx"]
        valid = t > 2
        fit_time, measured = t[valid], real[valid]
        rmse = [
            np.mean((measured - np.interp(fit_time - d / 120, t, simulated)) ** 2)
            for d in range(19)
        ]
        delays[row["joint"]] = int(np.argmin(rmse))
    for row in rows:
        with np.load(output / row["trace"]) as data:
            t, real, simulated = data["t"], data["real"], data["physx"]
        valid = t > 2
        delay = delays[row["joint"]] / 120
        shifted = np.interp(t[valid] - delay, t, simulated)
        row.update(
            baseline_rmse_rad=float(np.mean((real[valid] - simulated[valid]) ** 2) ** 0.5),
            latency_adjusted_rmse_rad=float(np.mean((real[valid] - shifted) ** 2) ** 0.5),
            fitted_delay_s=delay,
        )
    return rows


def main():
    parser = argparse.ArgumentParser(__doc__)
    for key in ("data", "asset", "experience", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    captures = sorted((args.data / "20260605_001412/csv").glob("joint*_chirp.csv"))
    for run in ("20260611_201935", "20260611_204124"):
        captures.extend(sorted((args.data / run / "csv").glob("joint*.csv")))
    if len(captures) != 24:
        raise ValueError(
            "expected six fit chirps, six independent chirps and twelve step captures"
        )
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True}, experience=str(args.experience))
    status = 1
    try:
        rows = score(replay(captures, args.asset, args.output), args.output)
        report = dict(
            physics="Isaac Sim 6.1 CPU PhysX TGS at 120 Hz",
            command="100 Hz recorded post-EMA, zero-order hold",
            measured_torque=False,
            calibrated_saturation=False,
            unidentified=[
                "effort saturation",
                "contact response",
                "firmware and payload identity",
                "gripper response",
            ],
            fitted_parameter="effective time delay only",
            runs=rows,
        )
        (args.output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        status = 0
    finally:
        app.close(exit_code=status)


if __name__ == "__main__":
    main()
