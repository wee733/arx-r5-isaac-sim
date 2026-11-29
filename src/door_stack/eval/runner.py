"""Closed-loop fixed-arm evaluation from wrist/ego pixels and proprioception."""

import argparse
from collections import deque
import json
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
from scipy.spatial.transform import Rotation

from door_stack.contracts.control import Control
from door_stack.contracts.policy_rpc import PolicyRPC
from door_stack.contracts.pose_codec import decode
from door_stack.sim.fixed import build_fixed, FixedStep


def run(args):
    from door_stack.sim import mdp
    from door_stack.sim.acceptance import acceptance_state, as_numpy
    from door_stack.sim.recorders import capture_pre_step, _body_pose
    from door_stack.sim.camera_rig import prepare_rgb

    stations = json.loads(args.stations.read_text())
    (point,) = [s for s in stations["stations"][args.split] if s["source"] == args.station_id]
    if args.seed not in stations["config"]["evaluation_replicates"]:
        raise ValueError("reset seed is outside frozen evaluation protocol")
    ctrl = Control.load(args.contract, args.condition)
    args.output.mkdir(parents=True, exist_ok=False)
    env = build_fixed(args.manifest, args.assets, ctrl, args.seed, point["offset"])
    try:
        arm = FixedStep(env, ctrl)
        camera_readiness = prepare_rgb(env, arm)
        strict = acceptance_state(env)
        wrist, ego = deque(maxlen=2), deque(maxlen=2)
        logs, latencies, physical = [], [], []
        failure, hold = None, 0
        rpc = PolicyRPC(args.socket, ctrl.horizon_steps, args.timeout)
        if args.checkpoint_id != rpc.checkpoint_id:
            rpc.close()
            raise ValueError("served checkpoint differs from registered checkpoint digest")
        chunk = None
        sensor = env.scene.sensors["wrist_camera"].cfg
        w, h = sensor.width, sensor.height
        last_frames = [-1, -1]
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
                    for n, (key, buffer) in enumerate((("wrist", wrist), ("ego", ego))):
                        image = as_numpy(observation[key + "_rgb"])[0].copy()
                        frame = int(as_numpy(env.scene.sensors[key + "_camera"].frame)[0])
                        if frame <= last_frames[n] or np.ptp(image) == 0:
                            raise ValueError(f"stale or empty {key} image in policy evaluation")
                        last_frames[n] = frame
                        if not buffer:
                            buffer.append(image)
                        buffer.append(image)
                    video.stdin.write(np.concatenate([wrist[-1], ego[-1]], axis=1).tobytes())
                    base = np.linalg.inv(_body_pose(env, "robot", "base_link")[0])
                    tool = base @ _body_pose(env, "robot", "link6")[0]
                    joints = as_numpy(mdp.robot_state(env))[0]
                    state = np.r_[
                        tool[:3, 3],
                        Rotation.from_matrix(tool[:3, :3]).as_rotvec(),
                        joints[6],
                        joints[:6],
                    ].astype("float32")
                    if i % ctrl.replan_steps == 0:
                        chunk = rpc.infer(
                            i / ctrl.policy_hz, state, np.stack(wrist), np.stack(ego)
                        )
                        latencies.append(time.monotonic() - t0)
                    target = chunk[i % ctrl.replan_steps].copy()
                    grip = float(target[6])
                    target[6] = np.clip(grip, 0, 0.044)
                    samples, post = arm.execute(decode(target[None])[0])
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
                "slip"
                if strict.first_loss[0] >= 0
                else "approach"
                if all(row[2 + 6] > 0.014 for row in logs)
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
            capture_to_dispatch_seconds=latencies,
        )
        result = dict(
            station_id=args.station_id,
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
            latency_s=latencies,
            gripper_saturation_frames=int(sum(row[1] != row[8] for row in logs)),
            camera_readiness=camera_readiness,
        )
        (args.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        return success
    finally:
        env.close()


def main():
    from isaaclab.app import AppLauncher

    root = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(__doc__)
    for key in ("output", "stations", "socket"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=root / "assets/workcells/fixed/manifest.json")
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
                    receipt = trial.output / "result.json"
                    if not receipt.exists():
                        run(trial)
                    row = json.loads(receipt.read_text())
                    if (
                        row["checkpoint"] != args.checkpoint_id
                        or row["condition"] != args.condition
                        or row["station_id"] != trial.station_id
                        or row["reset_seed"] != seed
                    ):
                        raise ValueError(f"evaluation resume binding failed in {receipt}")
                    results.append(row)
            (args.output / "matrix.json").write_text(
                json.dumps(results, indent=2, allow_nan=False)
            )
            status = 0
        else:
            status = 0 if run(args) else 2
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close(exit_code=status)
    raise SystemExit(status)
