"""Reuse Kit for a batch of independent stages. Retain every acceptance and rejection."""
import argparse
import json
from pathlib import Path
from time import monotonic
import h5py

from door_stack.data.fingerprint import file_digest
from door_stack.contracts.takeover import recorded_door_offset, open_stall_seconds, recorded_open_stall
from door_stack.contracts.disturbance import displacement_m, recovery_displacement_m
from .collect import run
from .feedback_expert import EpisodeRejected


def read_plan(path, *, recovery=False):
    specs = json.loads(path.read_text())
    parse = recovery_displacement_m if recovery else displacement_m
    for spec in specs:
        spec["disturbance_m"] = parse(spec["disturbance_m"])
    return specs


def run_batch(args, *, specs=None, policy=None):
    if args.batch_phase is None or args.batch_root is None or args.stations is None:
        raise ValueError("batch mode requires --batch-phase, --batch-root and --stations")
    if args.batch_phase == "collect" and args.physics_only:
        raise ValueError("training collection requires both RGB streams")
    if specs is None:
        specs = read_plan(args.batch_plan)
    manifest = json.loads(args.stations.read_text())
    rows = manifest["stations"]["training"]
    allowed = {row["source"] for row in rows}
    if not specs or len(specs) != len({spec["source_id"] for spec in specs}):
        raise ValueError("expected unique station IDs per batch")
    if any(spec["source_id"] not in allowed for spec in specs):
        raise ValueError("batch contains a station outside the frozen training region")
    if (args.qualified_source is None) != (args.control_gate is None):
        raise ValueError("--qualified-source and --control-gate must be supplied together")
    if policy is not None:
        from door_stack.contracts.takeover import training_door_offset
        geometry = {row["source"]: row["offset"] for row in rows}
        for spec in specs:
            spec["open_stall_s"] = open_stall_seconds(spec.get("open_stall_s", .5))
            spec["door_offset_station_xyz_m"] = training_door_offset(spec.get("door_offset_station_xyz_m", (0., 0., 0.)),
                    geometry[spec["source_id"]], manifest["config"]["bounds"]["training"]).tolist()
    elif args.batch_phase == "collect" and any("door_offset_station_xyz_m" in spec or "open_stall_s" in spec for spec in specs):
        raise ValueError("only online training accepts physical door reset perturbations or a stall window")
    args.batch_root.mkdir(exist_ok=True, parents=True)
    provider = None
    if args.qualified_source is not None:
        if args.batch_phase != "collect":
            raise ValueError("independent replay reads only the exported action sequence")
        from door_stack.autodata_plugin.collect import prepare_seed_provider
        provider = prepare_seed_provider(source=args.qualified_source, gate=args.control_gate, stations=args.stations,
                                         output=args.batch_root, configs=Path(__file__).resolve().parents[3] / "configs/autodata")
    for spec in specs:
        source = spec["source_id"]
        seed = int(spec["seed"])
        disturbance = spec["disturbance_m"]
        output = args.batch_root / source
        receipt = output / ("result.json" if args.batch_phase == "collect" else "replay.json")
        completed = receipt.is_file()
        if args.batch_phase == "replay" and not completed and not json.loads((output / "result.json").read_text())["passed"]:
            continue
        if completed:
            prior = json.loads(receipt.read_text())
            if prior["condition"] != args.condition or prior["reset_seed"] != seed:
                raise ValueError(f"resume requested with different controls for {source}")
            if not prior["passed"] and "failure_type" in prior and prior["failure_type"] != "EpisodeRejected":
                raise RuntimeError(f"unresolved infrastructure failure for {source}: {prior['error']}")
        if completed or args.batch_phase == "replay":
            with h5py.File(output / "episode.h5") as f:
                ep = f["episode"]
                if (ep.attrs["source_id"] != source or ep.attrs["split"] != "training"
                        or ep.attrs["disturbance_m"] != disturbance or ep.attrs["condition"] != args.condition
                        or ep.attrs["reset_seed"] != seed):
                    raise ValueError(f"resume does not match the registered trial for {source}")
                if "online" in ep and recorded_open_stall(ep["online"]) != open_stall_seconds(spec.get("open_stall_s", .5)):
                    raise ValueError(f"open-finger stall window differs from batch plan for {source}")
                if "online" in ep and recorded_door_offset(ep["online"]).tolist() != spec.get("door_offset_station_xyz_m", [0., 0., 0.]):
                    raise ValueError(f"physical door reset differs from batch plan for {source}")
                if args.batch_phase == "collect":
                    if policy is not None and ("online" not in ep or ep.attrs["policy_checkpoint"] != policy[1]):
                        raise ValueError(f"resume has a different live policy for {source}")
                    if policy is None and "online" in ep:
                        raise ValueError(f"resume is missing the online policy for {source}")
                    expected = [] if provider is None else [provider.source_id]
                    parents = json.loads(ep.attrs["parent_sources_json"]) if "parent_sources_json" in ep.attrs else []
                    if parents != expected or (parents and ep.attrs["parent_episode_sha256"] != provider.parent_digest):
                        raise ValueError(f"resume has a different AutoData parent for {source}")
        if completed:
            if (args.batch_phase == "replay" and (prior["source_hdf5_sha256"] != file_digest(output / "episode.h5")
                    or prior["exported_action_sha256"] != file_digest(output / "wire_actions.npy"))):
                raise ValueError(f"completed replay is bound to a different artifact for {source}")
            if args.batch_phase == "collect" or not prior["passed"]:
                continue
            if (output / "replay_120hz.json").is_file():
                from door_stack.contracts.replay_substeps import verify_sidecar
                verify_sidecar(output, source_sha256=prior["source_hdf5_sha256"],
                               wire_sha256=prior["exported_action_sha256"])
                continue
        if args.batch_phase == "replay":
            replay = output / "episode.h5"
        else:
            replay = None
        trial_args = argparse.Namespace(**vars(args))
        trial_args.output, trial_args.replay = output, replay
        trial_args.source_id, trial_args.seed, trial_args.disturbance_m = source, seed, disturbance
        started = monotonic()
        try:
            passed = run(trial_args, pregrasp_provider=provider, policy=policy,
                         door_offset=spec["door_offset_station_xyz_m"] if policy is not None else (0., 0., 0.),
                         open_stall_s=spec["open_stall_s"] if policy is not None else .5)
        except EpisodeRejected:
            passed = False
        print(f"BATCH {args.batch_phase} {source} passed={passed} wall_s={monotonic() - started:.2f}", flush=True)
