"""Count attempted stations and select paired training sources after independent replay."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from .auditor import columns, measured_substeps


SOURCE_DIGEST_FIELDS = ("source_hdf5_sha256", "exported_action_sha256", "trace_sha256")


def distribution(rows, bounds):
    xyz = np.asarray([r["offset"] for r, _ in rows], dtype=float).reshape(-1, 3)
    bins = np.histogramdd(xyz, bins=4, range=bounds)[0].astype(int)
    return dict(
        sources=len(rows),
        distinct_geometry=len(np.unique(xyz, axis=0)),
        occupied_cells=int(np.count_nonzero(bins)),
        total_cells=int(bins.size),
        counts_by_axis=[bins.sum(axis=axes).tolist() for axes in ((1, 2), (0, 2), (0, 1))],
        offset_min=xyz.min(axis=0).tolist() if len(rows) else [],
        offset_max=xyz.max(axis=0).tolist() if len(rows) else [],
        bin_counts=bins.tolist(),
    )


def inventory(campaign, station_file, order_file):
    stations = json.loads(station_file.read_text())
    schedule = json.loads(order_file.read_text())
    sites = {row["source"]: row["offset"] for row in stations["stations"]["training"]}
    rows, admitted = [], []
    for attempt in schedule:
        name = attempt["source_id"]
        root = campaign / name
        raw = root / "episode.h5"
        result_path = root / "result.json"
        replay_path = root / "replay.json"
        record = dict(**attempt, offset=sites[name], status="scheduled")
        if result_path.is_file():
            result = json.loads(result_path.read_text())
            if (
                result["reset_seed"] != attempt["seed"]
                or result["condition"] != "B"
                or result["station_offset"] != sites[name]
            ):
                raise ValueError(f"{name} differs from the preregistered attempt")
            if not result["passed"]:
                record.update(status="collection_rejected", first_failure=result["first_failure"])
                if "error" in result:
                    record["reason"] = result["error"]
            elif replay_path.is_file():
                replay = json.loads(replay_path.read_text())
                if not replay["passed"]:
                    record.update(status="replay_rejected", first_failure=replay["first_failure"])
                elif not (root / "replay_120hz.json").is_file():
                    record["status"] = "awaiting_substeps"
                else:
                    measured = measured_substeps(root, replay)
                    if measured["passed"] is not True:
                        record.update(status="replay_rejected",
                                      first_failure_tick=measured["first_failure_tick"])
                        rows.append(record)
                        continue
                    with h5py.File(raw) as source, np.load(root / "replay.npz") as trace:
                        episode = source["episode"]
                        if measured["fps"] != episode.attrs["fps"]:
                            raise ValueError(f"independent replay control frequency differs at {name}")
                        if episode.attrs["disturbance_m"] != attempt["disturbance_m"]:
                            raise ValueError(f"unregistered disturbance in {name}")
                        if "online" in episode:
                            from door_stack.contracts.takeover import recorded_door_offset, recorded_open_stall, open_stall_seconds
                            seconds = recorded_open_stall(episode["online"])
                            if seconds != open_stall_seconds(attempt.get("open_stall_s", .5)):
                                raise ValueError(f"open-finger stall window differs from campaign plan in {name}")
                            record["open_stall_s"] = seconds
                            reset = recorded_door_offset(episode["online"]).tolist()
                            if reset != attempt.get("door_offset_station_xyz_m", [0., 0., 0.]):
                                raise ValueError(f"unregistered physical door reset in {name}")
                            record["door_offset_station_xyz_m"] = reset
                        *_, audit = columns(episode, stations, replay, trace)
                        if audit["source_id"] != name or audit["split"] != "training":
                            raise ValueError(f"training source identity differs at {name}")
                        record.update(
                            status="admitted",
                            supervised_frames=int(episode["expert_label_valid"][:].sum()),
                            recovery_frames=audit["recovery_frames"],
                            parent_source_ids=audit["parent_source_ids"],
                            **{key: measured[key] for key in SOURCE_DIGEST_FIELDS},
                        )
                    admitted.append((record, raw))
            else:
                record["status"] = "awaiting_replay"
        elif raw.is_file():
            record["status"] = "in_progress"
        rows.append(record)
    bounds = np.array(stations["config"]["bounds"]["training"])
    combined = distribution(admitted, bounds)
    augmented = [(r, p) for r, p in admitted if r["parent_source_ids"]]
    counts = {
        key: sum(row["status"] == key for row in rows)
        for key in (
            "scheduled",
            "in_progress",
            "collection_rejected",
            "awaiting_replay",
            "awaiting_substeps",
            "replay_rejected",
            "admitted",
        )
    }
    report = dict(
        counts=counts,
        attempted_sites=len(rows) - counts["scheduled"],
        rejected_sites=counts["collection_rejected"] + counts["replay_rejected"],
        **combined,
        autodata=distribution(augmented, bounds),
        bounds=bounds.tolist(),
        attempts=rows,
    )
    return report, admitted


def select_pairs(admitted):
    paired = {"narrow": [], "continuous": []}
    for recovery in (False, True):
        sides = {
            group: [
                (r, p)
                for r, p in admitted
                if r["coverage"] == group and bool(r["disturbance_m"]) == recovery
            ]
            for group in paired
        }
        n = min(map(len, sides.values()))
        if n == 0:
            raise ValueError(
                "matched coverage requires both demonstrated normal and recovery episodes"
            )
        for group in paired:
            paired[group].extend(sides[group][:n])
    return paired


def strict_sources(admitted, ledger):
    ids = set(ledger["accepted_source_ids"])
    rows = [(r, p) for r, p in admitted if r["parent_source_ids"] and r["source_id"] in ids]
    if (ledger["prerequisites_passed"] is not True or ledger["pending_source_ids"]
            or len(ids) != ledger["verified_count"] or len(ids) != len(ledger["accepted_source_ids"])
            or len(rows) != len(ids) or {r["source_id"] for r, _ in rows} != ids):
        raise ValueError("formal replay ledger differs from physically verified sources")
    for record, _ in rows:
        name = record["source_id"]
        receipt = ledger["sources"][name]
        if receipt["passed"] is not True or any(receipt[k] != record[k] for k in SOURCE_DIGEST_FIELDS):
            raise ValueError(f"strict replay source approval differs for {name}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("campaign", "stations", "order", "output", "attempt-ledger"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--train-lists",
        action="store_true",
        help="emit paired train lists after at least 200 admissions",
    )
    p.add_argument("--substep-ledger", type=Path,
                   help="completed 120 Hz replay admissions for the formal acquisition")
    args = p.parse_args()
    if args.train_lists and args.substep_ledger is None:
        p.error("formal train lists require the independent 120 Hz replay ledger")
    args.output.mkdir(parents=True, exist_ok=True)
    report, admitted = inventory(args.campaign, args.stations, args.order)
    ledger = json.loads(args.attempt_ledger.read_text())
    prior_rejections = ledger["infrastructure_rejections"]
    report["infrastructure_rejections"] = prior_rejections
    report["attempted"] = report["attempted_sites"] + len(prior_rejections)
    report["rejected"] = report["rejected_sites"] + len(prior_rejections)
    (args.output / "coverage.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if args.train_lists:
        verified = json.loads(args.substep_ledger.read_text())
        admitted = strict_sources(admitted, verified)
        geometry = distribution(admitted, report["bounds"])
        if (len(admitted) < 200 or geometry["distinct_geometry"] != len(admitted)
                or not np.all(np.array(geometry["counts_by_axis"]) > 0)):
            raise ValueError("insufficient independently admitted continuous training data")
        paired = select_pairs(admitted)
        common_budget = min(
            sum(r["supervised_frames"] for r, p in rows) for rows in paired.values()
        )
        plans = dict(frame_budget=common_budget)
        for key, rows in dict(**paired, all=admitted).items():
            plans[key] = {
                "sources": [str(path.resolve()) for r, path in rows],
                "source_bindings": [
                    dict(path=str(path.resolve()), source_id=r["source_id"],
                         **{key: r[key] for key in SOURCE_DIGEST_FIELDS})
                    for r, path in rows
                ],
                "recovery_episodes": sum(bool(r["disturbance_m"]) for r, path in rows),
                "distribution": distribution(rows, report["bounds"]),
            }
        (args.output / "train-lists.json").write_text(json.dumps(plans, indent=2))


if __name__ == "__main__":
    main()
