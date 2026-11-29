"""Closed-loop fixed and floating arm evaluation from wrist/ego pixels and proprioception."""

import argparse
from collections import deque
import json
from pathlib import Path
import subprocess
import time
import traceback
from uuid import uuid4

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from door_stack.contracts.control import Control
from door_stack.contracts.outputs import resume_output
from door_stack.contracts.policy_rpc import PolicyRPC
from door_stack.contracts.pose_codec import decode
from door_stack.data.auditor import file_digest
from door_stack.eval.stage_metrics import grasp_attempts
from door_stack.sim.fixed import build_fixed, FixedStep


def run(args):
    from door_stack.sim.acceptance import acceptance_state, as_numpy
    from door_stack.sim.recorders import capture_pre_step, _body_pose
    from door_stack.sim.camera_rig import prepare_rgb
    from door_stack.sim.knob import KnobTarget

    stations = json.loads(args.stations.read_text())
    (point,) = [s for s in stations["stations"][args.split] if s["source"] == args.station_id]
    if args.seed not in stations["config"]["evaluation_replicates"]:
        raise ValueError("reset seed is outside frozen evaluation protocol")
    ctrl = Control.load(args.contract, args.condition)
    args.output.mkdir(parents=True, exist_ok=False)
    floating = args.embodiment == "b2arx"
    if floating:
        from door_stack.sim.floating import build_floating, FloatingStep
    build = build_floating if floating else build_fixed
    env = build(args.manifest, args.assets, ctrl, args.seed, point["offset"])
    try:
        arm = FloatingStep(env, ctrl) if floating else FixedStep(env, ctrl)
        standing = arm.settle(args.output) if floating else None
        camera_readiness = prepare_rgb(env, arm)
        strict = acceptance_state(env)
        reference = KnobTarget(
            yaml.safe_load((args.assets / "door/asset_spec.yaml").read_text())["semantics"]
        )
        grasp_errors, premature_closures, open_at_target = [], [], []
        wrist, ego = deque(maxlen=2), deque(maxlen=2)
        logs, physical = [], []
        states, error_xyz = [], []
        dispatch_seconds, rpc_seconds, rpc_frames = [], [], []
        safety = []

        def sample_safety(tick, state):
            arms, clearance = state["arm_contacts"], state["camera_clearance"]
            fingers = np.linalg.norm(state["finger_contacts"][0, :, 0], axis=-1)
            strict.observe_knob_tick(0, tick, state["door_joint_pos"][0, 0], fingers)
            safety.append([tick, np.linalg.norm(arms[0], axis=-1).max(),
                           clearance.reshape(-1)[0], *fingers, *state["door_joint_pos"][0]])
            # RuntimeAcceptance.update will consume the final substep below.
            if tick % ctrl.substeps:
                strict.observe_safety([0], arms, clearance)

        failure, hold = None, 0
        rpc = PolicyRPC(args.socket, ctrl.horizon_steps, args.timeout, args.seed)
        if args.checkpoint_id != rpc.checkpoint_id:
            rpc.close()
            raise ValueError("served checkpoint differs from registered checkpoint digest")
        chunk = None
        sensor = env.scene.sensors["wrist_camera"].cfg
        w, h = sensor.width, sensor.height
        camera_frames = []
        video_path = args.output / "rollout.mp4"
        with video_path.with_suffix(".ffmpeg.log").open("w") as err:
            video = subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-n",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    f"{2 * w}x{h}",
                    "-framerate",
                    str(ctrl.policy_hz),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    str(video_path),
                ],
                stdin=subprocess.PIPE,
                stderr=err,
            )
            try:
                for i in range(args.seconds * ctrl.policy_hz):
                    t0 = time.monotonic()
                    _, observation = capture_pre_step(env)
                    frame_ids = []
                    for key, buffer in (("wrist", wrist), ("ego", ego)):
                        image = as_numpy(observation[key + "_rgb"])[0].copy()
                        frame = int(as_numpy(env.scene.sensors[key + "_camera"].frame)[0])
                        if frame < 0 or np.ptp(image) == 0:
                            raise ValueError(f"stale or empty {key} image in policy evaluation")
                        frame_ids.append(frame)
                        if not buffer:
                            buffer.append(image)
                        buffer.append(image)
                    if (frame_ids[0] != frame_ids[1] or
                            (camera_frames and frame_ids[0] != camera_frames[-1][0] + 1)):
                        raise ValueError("policy images come from missing or different capture ticks")
                    camera_frames.append(frame_ids)
                    video.stdin.write(np.concatenate([wrist[-1], ego[-1]], axis=1).tobytes())
                    base = np.linalg.inv(_body_pose(env, "robot", "base_link")[0])
                    tool = base @ _body_pose(env, "robot", "link6")[0]
                    joints = as_numpy(observation["joint_pos"])[0]
                    state = np.r_[
                        tool[:3, 3],
                        Rotation.from_matrix(tool[:3, :3]).as_rotvec(),
                        joints[6],
                        joints[:6],
                    ].astype("float32")
                    states.append(state)
                    if i % ctrl.replan_steps == 0:
                        images = np.stack(wrist), np.stack(ego)
                        rpc_start = time.monotonic()
                        chunk = rpc.infer(i / ctrl.policy_hz, state, *images)
                        rpc_seconds.append(time.monotonic() - rpc_start)
                        rpc_frames.append(i)
                    target = chunk[i % ctrl.replan_steps].copy()
                    grip = float(target[6])
                    target[6] = np.clip(grip, 0, 0.044)
                    # Evaluation truth stays downstream of the policy request.
                    residual = reference.in_mount(env, base)[:3, 3] - tool[:3, 3]
                    error_xyz.append(residual)
                    error = float(np.linalg.norm(residual))
                    grasp_errors.append(error)
                    if strict.knob_grasp[0] < 0:
                        if target[6] <= 0.014 and error > 0.012:
                            premature_closures.append(i)
                        if target[6] > 0.014 and error < 0.004:
                            open_at_target.append(i)
                    action = decode(target[None])[0]
                    dispatch_seconds.append(time.monotonic() - t0)
                    samples, post = arm.execute(action, substep_observer=sample_safety)
                    strict.update(
                        [0],
                        post["door_joint_pos"],
                        post["finger_contacts"],
                        post["arm_contacts"],
                        post["camera_clearance"],
                        panel_normal=post["panel_pose"][:, :3, 1],
                    )
                    speeds = np.stack([s[3] for s in samples])
                    peak = np.abs(speeds).max()
                    physical.extend(speeds)
                    logs.append([i, grip, *target, *post["door_joint_pos"][0], peak])
                    if not strict.finite[0]:
                        raise ValueError("nonfinite PhysX contact or clearance sample")
                    if floating and arm.first_support_failure is not None:
                        failure = {"frame": i, "reason": "floating_support", **arm.first_support_failure}
                        break
                    if (
                        peak > ctrl.speed_limit
                        or strict.max_arm[0] > 2
                        or strict.min_clearance[0] < 0.01
                        or strict.first_loss[0] >= 0
                    ):
                        reason = (
                            "arm_speed"
                            if peak > ctrl.speed_limit
                            else "arm_contact"
                            if strict.max_arm[0] > 2
                            else "clearance"
                            if strict.min_clearance[0] < 0.01
                            else "grip_lost"
                        )
                        failure = {"frame": i, "reason": reason}
                        if reason == "grip_lost":
                            failure["tick"] = int(strict.loss_tick[0])
                        break
                    hold = hold + 1 if strict.accepted()[0] else 0
                    if hold >= ctrl.hold_steps:
                        break
            finally:
                rpc.close()
                video.stdin.close()
                if video.wait() != 0:
                    raise RuntimeError(f"failed to encode {video_path}")
        success = hold >= ctrl.hold_steps and failure is None
        summary = strict.summary(0)
        if not success:
            if failure is None:
                failure = dict(reason="timeout", frame=len(logs) - 1)
            failure["phase"] = (
                "support"
                if failure["reason"] == "floating_support"
                else "slip"
                if strict.first_loss[0] >= 0
                else "approach"
                if min(grasp_errors) > 0.012 and strict.knob_grasp[0] < 0
                else "grasp"
                if strict.knob_grasp[0] < 0
                else "unlock"
                if strict.unlock[0] < 0
                else "pull"
                if strict.gap[0] < 0
                else "hold"
            )
        np.savez_compressed(
            args.output / "physical.npz",
            control=logs,
            arm_vel_120hz=physical,
            wrist_ego_frame_ids=np.asarray(camera_frames, dtype=np.int64),
            observation_state=states,
            rpc_observation_frame=rpc_frames,
            rpc_roundtrip_seconds=rpc_seconds,
            capture_to_dispatch_seconds=dispatch_seconds,
            pre_action_grasp_error_xyz_mount_m=error_xyz,
            pre_action_grasp_error_m=grasp_errors,
            safety_120hz=np.asarray(safety),
            safety_columns=np.asarray(["tick", "max_arm_contact_n", "camera_clearance_m",
                                       "left_knob_n", "right_knob_n", "hinge_rad", "handle_rad", "latch_m"]),
            **({f"b2_{k}": v for k, v in arm.trace.items()} if floating else {}),
        )
        result = dict(
            station_id=args.station_id,
            embodiment=args.embodiment,
            station_offset=point["offset"],
            split=args.split,
            reset_seed=args.seed,
            checkpoint=args.checkpoint_id,
            condition=args.condition,
            strict=success,
            first_failure=failure,
            physical=summary,
            peak_arm_rad_s=float(np.max(np.abs(physical))),
            seconds_above_limit=float(np.sum(np.abs(physical).max(axis=1) > 1) / 120),
            hold_s=hold / ctrl.policy_hz,
            frames=len(logs),
            video=str(video_path),
            evidence_sha256=rollout_hashes(args.output),
            capture_to_dispatch_s=dispatch_seconds,
            rpc_roundtrip_s=rpc_seconds,
            gripper_saturation_frames=int(sum(row[1] != row[8] for row in logs)),
            camera_readiness=camera_readiness,
            approach_diagnostics=dict(
                min_error_m=min(grasp_errors),
                premature_close_frames=premature_closures,
                open_at_target_frames=open_at_target,
                off_target_threshold_m=0.012,
                aligned_threshold_m=0.004,
                closed_threshold_m=0.014,
            ),
        )
        if floating:
            from door_stack.data.auditor import file_digest
            result["floating_support"] = dict(
                standing=standing, execution=arm.stability.summary(),
                standing_trace_sha256=file_digest(args.output / "standing.npz"),
                first_support_failure=arm.first_support_failure,
            )
        result["grasp_attempts"] = grasp_attempts(
            np.asarray(logs)[:, 8], grasp_errors, summary["knob_grasp_frame"]
        )
        partial = args.output / "result.partial"
        partial.write_text(json.dumps(result, indent=2, allow_nan=False))
        partial.replace(args.output / "result.json")
        return success
    finally:
        env.close()


def rollout_hashes(output):
    products = {}
    for name in ("rollout.mp4", "physical.npz"):
        path = output / name
        if path.stat().st_size == 0:
            raise ValueError(f"empty rollout artifact: {path}")
        products[name] = file_digest(path)
    return products


def read_trial(output):
    from door_stack.contracts.replay_substeps import raw_knob_hold

    row = json.loads((output / "result.json").read_text())
    if row["evidence_sha256"] != rollout_hashes(output):
        raise ValueError(f"rollout evidence differs from its receipt in {output}")
    with np.load(output / "physical.npz", allow_pickle=False) as trace:
        columns = trace["safety_columns"].tolist()
        samples = trace["safety_120hz"]
        if not np.array_equal(samples[:, columns.index("tick")], np.arange(1, len(samples) + 1)):
            raise ValueError(f"missing 120 Hz policy physics tick in {output}")
        raw = raw_knob_hold(samples[:, columns.index("hinge_rad")],
                            samples[:, [columns.index("left_knob_n"), columns.index("right_knob_n")]])
    if raw != row["physical"]["knob_hold_120hz"]:
        raise ValueError(f"120 Hz bilateral grip differs from its policy receipt in {output}")
    return row


def matrix_trial(trial, site):
    with resume_output(trial.output, "result.json") as complete:
        if not complete:
            run(trial)
        row = read_trial(trial.output)
        expected = dict(
            checkpoint=trial.checkpoint_id,
            embodiment=trial.embodiment,
            condition=trial.condition,
            station_id=site["source"],
            station_offset=site["offset"],
            reset_seed=trial.seed,
            split=trial.split,
        )
        if any(row[key] != value for key, value in expected.items()):
            raise ValueError(f"evaluation resume binding failed in {trial.output}")
        return row


def main():
    from isaaclab.app import AppLauncher

    root = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(__doc__)
    for key in ("output", "stations", "socket"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--embodiment", choices=("fixed", "b2arx"), default="fixed")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--assets", type=Path, default=root / "assets")
    p.add_argument("--contract", type=Path, default=root / "configs/contracts/arx_fixed.yaml")
    p.add_argument("--condition", choices=list("ABC"), required=True)
    p.add_argument("--split", choices=["training", "development", "sealed"], required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--station-id")
    mode.add_argument(
        "--matrix", action="store_true", help="all preregistered resets in the requested split"
    )
    p.add_argument("--checkpoint-id", required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--timeout", type=float, default=30.0)
    args = p.parse_args()
    if args.manifest is None:
        workcell = {"fixed": "fixed", "b2arx": "floating"}[args.embodiment]
        args.manifest = args.assets / "workcells" / workcell / "manifest.json"
    if args.matrix and args.split == "training":
        p.error("use a single training station for diagnostic rollouts")
    if args.matrix == (args.seed is not None):
        p.error("provide a seed only with a single station")
    app = AppLauncher(headless=True, enable_cameras=True, device="cpu").app
    status = 1
    try:
        if args.matrix:
            frozen = json.loads(args.stations.read_text())
            results = []
            for site in frozen["stations"][args.split]:
                for seed in frozen["config"]["evaluation_replicates"]:
                    trial = argparse.Namespace(**vars(args))
                    trial.station_id, trial.seed = site["source"], seed
                    trial.output = args.output / trial.station_id / str(seed)
                    row = matrix_trial(trial, site)
                    results.append(row)
            partial = args.output / f".matrix-{uuid4().hex}.partial"
            partial.write_text(json.dumps(results, indent=2, allow_nan=False))
            partial.replace(args.output / "matrix.json")
            status = 0
        else:
            status = 0 if run(args) else 2
    except Exception:
        traceback.print_exc()
        raise
    finally:
        # The synchronous render and ffmpeg stream are closed before this point.
        app.close(wait_for_replicator=False, exit_code=status)
    raise SystemExit(status)
