"""Replay one frozen fixed-arm expert reference in a fresh PhysX process per condition."""

import argparse
import json
from pathlib import Path
import h5py
import numpy as np
from door_stack.contracts.pose_codec import decode, encode

from door_stack.contracts.control import Control
from door_stack.sim.fixed import build_fixed, FixedStep


def reference(path, control):
    with h5py.File(path) as f:
        episode = f["data/demo_0"]
        actions = episode["actions"][:]
        phases = episode["obs/diagnostics/phase_id"][:]
        names = json.loads(episode.attrs["phase_names"])
    stride = 30 // control.policy_hz
    if len(actions) % stride:
        raise ValueError("reference duration is not divisible at selected frequency")
    # Match end-of-interval waypoints (and therefore phase endpoints) at both rates.
    return actions[stride - 1 :: stride], phases[stride - 1 :: stride], names


def evaluate(args):
    from door_stack.sim.acceptance import RuntimeAcceptance
    from door_stack.sim.recorders import _body_pose, read_physical_state

    control = Control.load(args.contract, args.condition)
    if args.export is None:
        actions, phases, names = reference(args.source, control)
        # Export the wire representation and decode in a separate replay process.
        encoded = encode(actions)
        np.savez(
            args.output / "exported.npz",
            pose_actions=encoded.astype("float32"),
            phases=phases,
            names=names,
            hz=control.policy_hz,
        )
    else:
        with np.load(args.export, allow_pickle=False) as archive:
            encoded, phases, names = (
                archive["pose_actions"],
                archive["phases"],
                archive["names"].tolist(),
            )
            if archive["hz"] != control.policy_hz:
                raise ValueError("exported and requested policy frequency differ")
        actions = decode(encoded)
    env = build_fixed(
        args.manifest, args.assets, control, args.seed, [0.0, 0.0, 0.0], with_cameras=False
    )
    try:
        session = FixedStep(env, control)
        strict = RuntimeAcceptance(1)
        ticks, raw, shaped, velocities, frame, signals = [], [], [], [], [], []
        first = None
        continuous_hold = 0
        for i, (phase, action) in enumerate(zip(phases, actions, strict=True)):
            pre = read_physical_state(env)
            strict.observe_safety([0], pre["arm_contacts"], pre["camera_clearance"])
            samples, post = session.execute(action)
            strict.update(
                [0],
                post["door_joint_pos"],
                post["finger_contacts"],
                post["arm_contacts"],
                post["camera_clearance"],
                panel_normal=post["panel_pose"][:, :3, 1],
            )
            for tick, target, limited, vel in samples:
                ticks.append(tick)
                raw.append(target)
                shaped.append(limited)
                velocities.append(vel)
                frame.append(i)
                if first is None and np.max(np.abs(vel)) > control.speed_limit:
                    first = dict(phase=names[phase], tick=tick, reason="arm_speed")
            if first is None and (
                strict.max_arm[0] > 2
                or strict.min_clearance[0] < 0.01
                or strict.first_loss[0] >= 0
            ):
                first = dict(
                    phase=names[phase], tick=session.tick, reason="contact_clearance_or_hold"
                )
            signals.append(
                [
                    *post["door_joint_pos"][0],
                    *np.linalg.norm(post["finger_contacts"][0, :, 0], axis=-1),
                    post["camera_clearance"][0, 0],
                    np.max(np.linalg.norm(post["arm_contacts"][0], axis=-1)),
                    *_body_pose(env, "robot", "link6")[0, :3, 3],
                ]
            )
            continuous_hold = continuous_hold + 1 if strict.accepted()[0] else 0
        peak = np.abs(velocities).max(axis=1)
        summary = strict.summary(0)
        velocity_ok = bool(peak.max() <= control.speed_limit)
        if first is None and not summary["accepted"]:
            first = dict(phase=names[phases[-1]], tick=session.tick, reason=summary["reasons"])
        regrasp_checks = strict._checks(np.array([0]))
        regrasp = all(v[0] for key, v in regrasp_checks.items() if key != "continuous_knob_hold")
        success = bool(
            velocity_ok and continuous_hold >= control.hold_steps and summary["accepted"]
        )
        row = dict(
            condition=args.condition,
            seed=args.seed,
            mode="independent_replay" if args.export else "control",
            strict=success,
            task_with_regrasp=bool(regrasp and velocity_ok),
            physical=summary,
            final_hold_s=continuous_hold / control.policy_hz,
            peak_arm_rad_s=float(peak.max()),
            seconds_above_limit=float(np.sum(peak > control.speed_limit) / 120),
            first_failure=first,
            source=str(args.source),
            policy_hz=control.policy_hz,
            hz=120,
            replan_steps=control.replan_steps,
            horizon_steps=control.horizon_steps,
            control_source="frozen expert reference",
            diagnostic_full_duration=True,
        )
        np.savez_compressed(
            args.output / "physical.npz",
            tick=ticks,
            frame=frame,
            raw=raw,
            shaped=shaped,
            arm_vel=velocities,
            door_contacts_clearance_arm_eef=signals,
        )
        (args.output / "result.json").write_text(json.dumps(row, indent=2, allow_nan=False))
        return success
    finally:
        env.close()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(__doc__)
    for name in ("manifest", "assets", "contract", "source", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--condition", choices=list("ABC"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(headless=True, enable_cameras=False, device="cpu").app
    status = 1
    try:
        status = 0 if evaluate(args) else 2
    except Exception:
        import traceback

        failure = traceback.format_exc()
        (args.output / "failure.txt").write_text(failure)
        print(failure, flush=True)
        raise
    finally:
        app.close(exit_code=status)
    raise SystemExit(status)


if __name__ == "__main__":
    main()
