"""Retarget a replay-verified training source into frozen training stations and independently replay each output."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
from door_stack.contracts.disturbance import displacement_m


def main():
    from door_stack.data.autodata_sources import annotate_source
    from door_stack.data.auditor import columns
    from door_stack.data.fingerprint import file_digest
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gate", "source", "stations", "manifest", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source-id", help="Target training station ID")
    mode.add_argument("--batch-plan", type=Path, help="Frozen rows from the registered training order")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--disturbance-m", type=displacement_m, help="signed displacement along arm-mount Z, in metres")
    parser.add_argument("--contract", type=Path, default=root / "configs/contracts/arx_fixed.yaml")
    args = parser.parse_args()
    if args.batch_plan:
        if args.seed is not None or args.disturbance_m is not None:
            parser.error("batch seeds and displacements come from the frozen plan")
        from .bulk import generate
        generate(args,root)
        return
    if args.seed is None:
        parser.error("--source-id requires --seed")
    if args.disturbance_m is None:
        args.disturbance_m = 0.
    targets = json.loads(args.stations.read_text())["stations"]["training"]
    if args.source_id not in {s["source"] for s in targets}:
        parser.error("destination is outside the training split")
    with h5py.File(args.source) as f:
        if args.source_id == f["episode"].attrs["source_id"]:
            parser.error("augmentation requires a destination distinct from the parent source")
    args.output.mkdir(parents=True, exist_ok=False)
    annotated = args.output / "source.hdf5"
    audit = annotate_source(args.source, args.gate, args.stations, annotated, root / "configs/autodata")
    audit["annotation_sha256"] = file_digest(annotated)
    (args.output / "source.json").write_text(json.dumps(audit, indent=2))
    candidate = args.output / "candidate"
    common = ["--assets", str(root/"assets"), "--manifest", str(args.manifest), "--contract", str(args.contract)]
    collect = [sys.executable, "-m", "door_stack.autodata_plugin.collect", "--annotated", str(annotated), "--source-audit", str(args.output / "source.json"),
               "--output", str(candidate), "--seed", str(args.seed), "--source-id", args.source_id,
               "--condition", audit["controller"], "--stations", str(args.stations), "--disturbance-m",
               str(args.disturbance_m), *common]
    replay = [sys.executable, str(root/"scripts/02_collect_seeds.py"), "--replay", str(candidate/"episode.h5"), "--physics-only", *common]
    (args.output / "commands.json").write_text(json.dumps([collect, replay], indent=2))
    subprocess.run(collect, check=True)
    subprocess.run(replay, check=True)
    from door_stack.data.autodata_sources import _probe_replay
    _probe_replay(candidate, audit["controller"], bool(args.disturbance_m))
    with h5py.File(candidate / "episode.h5") as f:
        ep = f["episode"]
        if (ep.attrs["source_id"] != args.source_id or ep.attrs["split"] != "training"
                or ep.attrs["disturbance_m"] != args.disturbance_m
                or json.loads(ep.attrs["parent_sources_json"]) != [audit["source_id"]]):
            raise ValueError("Augmented episode does not preserve the qualified training lineage")
        with np.load(candidate / "replay.npz") as trace:
            _, _, _, result = columns(ep, json.loads(args.stations.read_text()),
                                      json.loads((candidate / "replay.json").read_text()), trace)
    (args.output / "audit.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
