import argparse
import hashlib
import json
from pathlib import Path
import traceback

import h5py
import numpy as np

from door_stack.contracts.control import Control
from door_stack.contracts.takeover import recorded_door_offset, training_door_offset, open_stall_seconds
from door_stack.contracts.disturbance import displacement_m, recovery_displacement_m
from door_stack.contracts.pose_codec import decode, encode
from door_stack.sim.fixed import build_fixed, FixedStep
from .feedback_expert import FeedbackExpert, PHASES
from .loaded_takeover import LOADED_PHASES, LoadedPrefix, LoadedTrial, run_loaded_takeover
from .recording import Trial


def export_actions(episode, path):
    """Persist the model-facing 7D float32 action sequence before independent replay."""
    with path.open("xb") as stream:
        if "online" in episode:
            wire = episode["online/wire_action"][:]
        elif "loaded" in episode:
            wire = episode["loaded/wire_action"][:]
        else:
            wire = encode(episode["executed_action"][:])
        np.save(stream, wire, allow_pickle=False)


def run(args, *, pregrasp_provider=None, policy=None, loaded_prefix=None, embodiment="fixed", substeps_only=False, door_offset=(0., 0., 0.), open_stall_s=.5):
    floating = embodiment == "b2arx"
    environment_name = {"fixed": "DoorStack-Fixed-v0", "b2arx": "DoorStack-Floating-v0"}[embodiment]
    loaded = loaded_prefix is not None
    if args.replay:
        source = h5py.File(args.replay, "r")
        episode = source["episode"]
        loaded = "intervention_kind" in episode.attrs and episode.attrs["intervention_kind"] == "loaded_takeover"
        offset = episode.attrs["station_offset"]
        if "online" in episode:
            door_offset = recorded_door_offset(episode["online"])
        seed, condition = int(episode.attrs["reset_seed"]), episode.attrs["condition"]
        disturbance = displacement_m(episode.attrs["disturbance_m"])
        needs_recovery = loaded or "online" in episode or bool(disturbance) or "policy_approach" in json.loads(episode.attrs["phase_names"])
        output = args.replay.parent
        receipt = output / "replay.json"
        if receipt.exists():
            from door_stack.data.fingerprint import file_digest
            from door_stack.contracts.replay_substeps import verify_sidecar
            existing = json.loads(receipt.read_text())
            if (episode.attrs["env_name"] != environment_name
                    or file_digest(args.replay) != existing["source_hdf5_sha256"]
                    or file_digest(output / "wire_actions.npy") != existing["exported_action_sha256"]):
                source.close()
                raise ValueError("existing replay belongs to a different workcell or source/actions")
            if (output / "replay_120hz.json").is_file():
                source.close()
                evidence = verify_sidecar(output, source_sha256=existing["source_hdf5_sha256"],
                                          wire_sha256=existing["exported_action_sha256"])
                return existing["passed"] and evidence["passed"]
            substeps_only = True
    else:
        output, seed, condition, disturbance = args.output, args.seed, args.condition, args.disturbance_m
        needs_recovery = loaded or bool(disturbance) or policy is not None
        output.mkdir(parents=True, exist_ok=False)
        receipt = output / "result.json"
        if args.source_id == "diagnostic_origin":
            split, offset = "diagnostic", [0., 0., 0.]
        else:
            manifest = json.loads(args.stations.read_text())
            row, = [s for s in manifest["stations"]["training"] if s["source"] == args.source_id]
            split, offset = "training", row["offset"]
        source = h5py.File(output / "episode.h5", "x")
        episode = source.create_group("episode")
        for key in ("obs_pre", "post_physics"):
            episode.create_group(key)
        phases = PHASES
        if policy is not None:
            phases = (*PHASES, "policy_control", "reopen", *LOADED_PHASES[1:])
            door_offset = training_door_offset(door_offset, offset, manifest["config"]["bounds"]["training"])
            episode.create_group("online").attrs.update(door_offset_station_xyz_m=door_offset,
                                                       open_stall_s=open_stall_seconds(open_stall_s))
            episode.attrs["intervention_kind"] = "online_dagger"
        if loaded:
            phases = (*PHASES, *LOADED_PHASES)
            episode.attrs["intervention_kind"] = "loaded_takeover"
            loaded_prefix.bind(episode)
        episode.attrs.update(source_id=args.source_id, split=split, station_offset=offset, reset_seed=seed,
                             condition=condition, phase_names=json.dumps(phases), disturbance_m=disturbance,
                             env_name=environment_name, station_offset_units="m,m,deg",
                             diagnostic_only=args.physics_only, object_ref="door")
    result = {"passed": False, "reset_seed": seed, "condition": condition, "station_offset": list(offset)}
    env = trial = session = None
    try:
        if episode.attrs["env_name"] != environment_name:
            raise ValueError("source and independently reset replay workcells differ")
        if args.replay:
            with args.replay.open("rb") as f:
                result["source_hdf5_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
            result["action_source"] = "decoded_export"
            wire = output / "wire_actions.npy"
            with wire.open("rb") as stream:
                result["exported_action_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
                stream.seek(0)
                exported = np.load(stream, allow_pickle=False)
            if exported.dtype != np.float32:
                raise ValueError("expected float32 model-exported actions")
            actions = decode(exported)
        if pregrasp_provider is not None:
            pregrasp_provider.bind(episode)
        control = Control.load(args.contract, condition)
        if floating:
            from door_stack.sim.floating import build_floating, FloatingStep
            env = build_floating(args.manifest, args.assets, control, seed, offset, with_cameras=not args.physics_only)
            session = FloatingStep(env, control)
            result["embodiment"] = embodiment
            result["standing"] = session.settle(output, name="replay_standing" if args.replay else "standing")
        else:
            env = build_fixed(args.manifest, args.assets, control, seed, offset, with_cameras=not args.physics_only, door_offset=door_offset)
            session = FixedStep(env, control)
        recorder = LoadedTrial if loaded else Trial
        trial = recorder(env, session, episode, not args.physics_only, replay=bool(args.replay), floating=floating)
        teacher = FeedbackExpert(env, session, Path(__file__).resolve().parents[3], trial, floating=floating)
        if trial.online:
            from scipy.spatial.transform import Rotation
            initial = json.loads(args.manifest.read_text())["assets"]
            nominal = np.asarray(initial["door"]["initial_pose"]["position"])
            basis = initial["robot"]["initial_pose"]["quaternion_xyzw"]
            requested_root = nominal + Rotation.from_quat(basis).apply(door_offset)
            actual_root = teacher.body_pose("door", "root")[:3, 3]
            np.testing.assert_allclose(actual_root, requested_root, rtol=0, atol=2e-6,
                                       err_msg="physical door root differs from its requested reset")
            trial.events["door_reset"] = dict(door_offset_station_xyz_m=list(door_offset),
                                              nominal_door_root_world_m=nominal.tolist(),
                                              nominal_station_quaternion_xyzw=basis,
                                              door_root_world_m=actual_root.tolist())
        if trial.rgb and not trial.replay:
            trial.prepare_rgb()
        if args.replay:
            phase_names = json.loads(episode.attrs["phase_names"])
            for i, (action, phase) in enumerate(zip(actions, episode["phase_id"], strict=True)):
                if loaded:
                    trial.send(exported[i], phase_names[phase])
                else:
                    trial.step(action, None, phase_names[phase])
            trace = dict(input_action=trial.input, arm_velocity=trial.velocities, door_joint_pos=trial.joints)
            if trial.online_trace:
                trace["online_post_observation"] = np.asarray(trial.online_trace)
            if trial.policy_trace:
                trace["policy_post_error_grip_min_knob_force"] = np.asarray(trial.policy_trace)
            if not substeps_only:
                np.savez_compressed(output / "replay.npz", **trace)
        else:
            episode.attrs["fps"] = control.policy_hz
            if loaded:
                run_loaded_takeover(teacher, loaded_prefix)
            elif policy is None:
                teacher.run(disturbance, pregrasp=pregrasp_provider(env) if pregrasp_provider else None)
            else:
                from .sim_dagger import run_policy_takeover
                run_policy_takeover(teacher, *policy, seed)
        result.update(trial.result(needs_recovery))
        if args.replay:
            recorded_success = bool(episode.attrs["strict"])
            if not recorded_success or len(trial.input) != len(actions):
                result["passed"] = False
            from door_stack.contracts.replay_substeps import write_sidecar
            data = {key: np.asarray(values) for key, values in trial.replay_substeps.items()}
            data.update(wire_action=exported, input_action=np.asarray(trial.input),
                        arm_velocity=np.concatenate(trial.velocities))
            detail = write_sidecar(output, data, int(episode.attrs["fps"]), result["source_hdf5_sha256"],
                                   result["exported_action_sha256"], result)
            result["passed"] = detail["passed"]
        return result["passed"]
    except Exception as e:
        result["failure_type"] = type(e).__name__
        if trial is not None and trial.input:
            result.update(trial.result(needs_recovery))
        result.update(passed=False, strict=False, recovery_passed=False, error=str(e), traceback=traceback.format_exc())
        print(result["traceback"], flush=True)
        raise
    finally:
        if floating and session is not None and session.trace:
            result["floating_support"] = session.stability.summary()
            prefix = "replay_floating_support" if args.replay else "floating_support"
            np.savez_compressed(output / f"{prefix}.npz", **session.trace)
        if not args.replay:
            episode.attrs["strict"] = bool(result["passed"])
            if result["passed"]:
                export_actions(episode, output / "wire_actions.npy")
        source.close()
        if not substeps_only:
            receipt.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        if env is not None:
            env.close()


def main(*, recovery=False):
    parser = argparse.ArgumentParser(description="Run or independently replay the door feedback expert.")
    root = Path(__file__).resolve().parents[3]
    parser.add_argument("--assets", type=Path, default=root / "assets")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--embodiment", choices=("fixed", "b2arx"), default="fixed")
    parser.add_argument("--contract", type=Path, default=root / "configs/contracts/arx_fixed.yaml")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--batch-plan", type=Path, help="frozen JSON list of training attempts")
    parser.add_argument("--batch-root", type=Path)
    parser.add_argument("--batch-phase", choices=("collect", "replay"))
    parser.add_argument("--qualified-source", type=Path, help="independently replayed parent training episode")
    parser.add_argument("--control-gate", type=Path, help="controller and recovery qualification for the parent")
    parser.add_argument("--stations", type=Path)
    parser.add_argument("--source-id")
    parser.add_argument("--condition", choices=list("ABC"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--physics-only", action="store_true", help="diagnostic, omit image observations")
    policy = loaded_prefix = None
    intervention = parser.add_mutually_exclusive_group()
    intervention.add_argument("--disturbance-m", type=recovery_displacement_m if recovery else displacement_m,
                              help="signed displacement along arm-mount Z, in metres")
    if recovery:
        intervention.add_argument("--policy-socket", type=Path, help="online policy control from reset with privileged measured takeover")
        intervention.add_argument("--loaded-prefix", type=Path, help="qualified recorded policy-prefix attempt directory")
        parser.add_argument("--policy-origin", type=Path, help="original RGB training-policy trial directory")
        parser.add_argument("--checkpoint-id")
        parser.add_argument("--open-stall-s", choices=(.5, 1.5), type=float,
                            help="open-finger stall window for this online training trial (seconds, default 0.5)")
        parser.add_argument("--door-offset-station-xyz-m", nargs=3, type=float, metavar=("X", "Y", "Z"),
                            help="physically move door at policy reset in station forward/lateral/up metres")
        parser.add_argument("--rpc-timeout", type=float, default=30.)
    args = parser.parse_args()
    open_stall_s = .5
    if recovery and args.open_stall_s is not None:
        if not args.policy_socket or not args.output:
            parser.error("select --open-stall-s only for a single online training trial, or specify it in each batch row")
        open_stall_s = args.open_stall_s
    door_offset = (0., 0., 0.)
    if recovery and args.door_offset_station_xyz_m is not None:
        if not args.policy_socket or not args.output:
            parser.error("physical door perturbation is supplied only for a single online policy rollout")
        door_offset = args.door_offset_station_xyz_m
    if not (recovery and args.loaded_prefix is not None):
        args.source_id = args.source_id if args.source_id is not None else "diagnostic_origin"
        args.seed = args.seed if args.seed is not None else 101
        args.condition = args.condition if args.condition is not None else "A"
    if (args.replay or args.batch_plan) and args.disturbance_m is not None:
        parser.error("replay and batch displacements must come from their source recording or plan")
    if args.batch_plan and args.embodiment != "fixed":
        parser.error("the frozen training campaign uses the fixed workcell")
    if recovery and ((args.loaded_prefix is None) != (args.policy_origin is None)):
        parser.error("--loaded-prefix and --policy-origin must be supplied together")
    if recovery and args.loaded_prefix is not None:
        if (not args.output or args.physics_only or args.stations is None or args.embodiment != "fixed"
                or args.checkpoint_id is not None):
            parser.error("recorded loaded takeover requires an RGB fixed training station and bound policy origin")
        loaded_prefix = LoadedPrefix.load(args.loaded_prefix, args.policy_origin, args.stations)
        identity = tuple(loaded_prefix.inputs[k] for k in ("station", "seed", "condition"))
        if any(arg is not None and arg != expected for arg, expected in
               zip((args.source_id, args.seed, args.condition), identity, strict=True)):
            parser.error("requested station, reset seed or controller differs from the recorded policy source")
        args.source_id, args.seed, args.condition = identity
        control = Control.load(args.contract, args.condition)
        if control.policy_hz != loaded_prefix.inputs["control_hz"] or control.physics_hz != loaded_prefix.inputs["physics_hz"]:
            parser.error("loaded takeover control rate differs from its qualified source")
        args.disturbance_m = 0.
    elif recovery and args.policy_socket is not None:
        if (not (args.output or (args.batch_plan and args.batch_phase == "collect")) or args.physics_only
                or args.condition != "B" or args.stations is None or args.embodiment != "fixed"
                or (not args.batch_plan and args.source_id == "diagnostic_origin") or not args.checkpoint_id or not np.isfinite(args.rpc_timeout)
                or args.rpc_timeout <= 0):
            parser.error("learned takeover requires an RGB training station, controller B, checkpoint ID and timeout")
        policy = (args.policy_socket, args.checkpoint_id, args.rpc_timeout)
        args.disturbance_m = 0.
        if args.batch_plan:
            from .batch import read_plan
            specs = read_plan(args.batch_plan)
            if any(row["disturbance_m"] != 0 for row in specs) or args.qualified_source or args.control_gate:
                parser.error("online batch uses live policy actions only and no injected scripted offsets")
    elif args.replay:
        with h5py.File(args.replay) as f:
            ep = f["episode"]
            disturbance = displacement_m(ep.attrs["disturbance_m"])
            if recovery and not ("intervention_kind" in ep.attrs and ep.attrs["intervention_kind"] in ("policy_takeover", "loaded_takeover", "online_dagger")):
                recovery_displacement_m(disturbance)
    elif args.batch_plan:
        from .batch import read_plan
        specs = read_plan(args.batch_plan, recovery=recovery)
    elif args.disturbance_m is None:
        args.disturbance_m = .045 if recovery else 0.
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=not args.physics_only, device="cpu").app
    code = 1
    try:
        if args.batch_plan:
            from .batch import run_batch
            run_batch(args, specs=specs, policy=policy)
            print(f"BATCH_COMPLETE {args.batch_phase} {args.batch_plan.name}", flush=True)
            code = 0
        else:
            code = 0 if run(args, policy=policy, loaded_prefix=loaded_prefix, embodiment=args.embodiment, door_offset=door_offset, open_stall_s=open_stall_s) else 2
    except Exception:
        traceback.print_exc()
        raise
    finally:
        # Each render is synchronous and run() has already closed HDF5 and its
        # PhysX stage. There is no queued Replicator writer to wait for.
        app.close(wait_for_replicator=False, exit_code=code)
    raise SystemExit(code)
