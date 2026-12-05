"""Dispatch a frozen training cohort through the normal collector and independent replay."""

import argparse
import json
import subprocess
import sys

import h5py

from door_stack.data.fingerprint import file_digest
from door_stack.data.campaign import order
from door_stack.data.coverage import inventory
from door_stack.data.source_provider import prepare_seed_provider
from door_stack.teacher.batch import run_batch


def check_plan(rows, schedule, parent_id):
    registered = {row["source_id"]: row for row in schedule}
    ids = [row["source_id"] for row in rows]
    if not ids or len(ids) != len(set(ids)) or parent_id in ids:
        raise ValueError("batch requires unique destinations distinct from the parent source")
    if any(row != registered.get(row["source_id"]) for row in rows):
        raise ValueError(
            "batch differs from a preregistered station, reset seed, disturbance or coverage"
        )


def generate(args, project):
    rows = json.loads(args.batch_plan.read_text())
    stations = json.loads(args.stations.read_text())
    with h5py.File(args.source) as parent:
        check_plan(rows, order(stations), parent["episode"].attrs["source_id"])
    provider = prepare_seed_provider(
        source=args.source,
        gate=args.gate,
        stations=args.stations,
        output=args.output,
        configs=project / "configs/autodata",
    )
    receipt = args.output / "batch_receipts" / file_digest(args.batch_plan)
    receipt.mkdir(parents=True, exist_ok=True)
    common = [
        sys.executable,
        str(project / "scripts/02_collect_seeds.py"),
        "--batch-plan",
        str(args.batch_plan),
        "--batch-root",
        str(args.output),
        "--condition",
        provider.controller,
        "--stations",
        str(args.stations),
        "--manifest",
        str(args.manifest),
        "--contract",
        str(args.contract),
    ]
    commands = {
        "collect": common
        + [
            "--batch-phase",
            "collect",
            "--qualified-source",
            str(args.source),
            "--control-gate",
            str(args.gate),
        ],
        "replay": common + ["--batch-phase", "replay", "--physics-only"],
    }
    (receipt / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
    for phase, command in commands.items():
        targets = [args.output / row["source_id"] for row in rows]
        if phase == "replay":
            targets = [
                path
                for path in targets
                if json.loads((path / "result.json").read_text())["passed"]
            ]
        filename = "result.json" if phase == "collect" else "replay.json"
        complete = all((path / filename).is_file() for path in targets)
        if phase == "replay" and complete:
            complete = all(not json.loads((path / filename).read_text())["passed"]
                           or (path / "replay_120hz.json").is_file() for path in targets)
        if complete:
            # The normal resume branch validates all flags, lineage and file digests without starting Kit.
            resume = argparse.Namespace(
                batch_plan=args.batch_plan,
                batch_phase=phase,
                batch_root=args.output,
                condition=provider.controller,
                stations=args.stations,
                assets=project / "assets",
                physics_only=phase == "replay",
                qualified_source=args.source if phase == "collect" else None,
                control_gate=args.gate if phase == "collect" else None,
            )
            run_batch(resume)
        else:
            subprocess.run(command, check=True)
    report, admitted = inventory(args.output, args.stations, args.batch_plan)
    for row, path in admitted:
        with h5py.File(path) as recording:
            if (
                row["parent_source_ids"] != [provider.source_id]
                or recording["episode"].attrs["parent_episode_sha256"] != provider.parent_digest
            ):
                raise ValueError(f"unverified AutoData ancestry for {row['source_id']}")
    report.update(
        parent_source_id=provider.source_id,
        parent_sha256=provider.parent_digest,
        batch_sha256=file_digest(args.batch_plan),
        station_manifest_sha256=file_digest(args.stations),
    )
    (receipt / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not admitted or len(admitted) + report["rejected_sites"] != len(rows):
        raise RuntimeError("the batch has no qualified output or contains unfinished trials")
    print(f"{len(admitted)}/{len(rows)} sources qualified; {receipt / 'audit.json'}", flush=True)
