"""Count attempted stations and select paired training sources after independent replay."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from .auditor import columns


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
                else:
                    with h5py.File(raw) as source, np.load(root / "replay.npz") as trace:
                        episode = source["episode"]
                        if episode.attrs["disturbance_m"] != attempt["disturbance_m"]:
                            raise ValueError(f"unregistered disturbance in {name}")
                        *_, audit = columns(episode, stations, replay, trace)
                        record.update(
                            status="admitted",
                            supervised_frames=int(episode["expert_label_valid"][:].sum()),
                            recovery_frames=audit["recovery_frames"],
                        )
                    admitted.append((record, raw))
            else:
                record["status"] = "awaiting_replay"
        elif raw.is_file():
            record["status"] = "in_progress"
        rows.append(record)
    bounds = np.array(stations["config"]["bounds"]["training"])
    hist = np.histogramdd(
        np.array([r["offset"] for r, p in admitted]).reshape(-1, 3), bins=4, range=bounds
    )[0]
    counts = {
        key: sum(row["status"] == key for row in rows)
        for key in (
            "scheduled",
            "in_progress",
            "collection_rejected",
            "awaiting_replay",
            "replay_rejected",
            "admitted",
        )
    }
    report = dict(
        counts=counts,
        attempted=len(rows) - counts["scheduled"],
        rejected=counts["collection_rejected"] + counts["replay_rejected"],
        occupied_cells=int(np.count_nonzero(hist)),
        total_cells=hist.size,
        bounds=bounds.tolist(),
        bin_counts=hist.astype(int).tolist(),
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("campaign", "stations", "order", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--train-lists",
        action="store_true",
        help="emit paired train lists after at least 200 admissions",
    )
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report, admitted = inventory(args.campaign, args.stations, args.order)
    (args.output / "coverage.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if args.train_lists:
        if len(admitted) < 200 or report["occupied_cells"] <= 1:
            raise ValueError("insufficient independently admitted continuous training data")
        paired = select_pairs(admitted)
        common_budget = min(
            sum(r["supervised_frames"] for r, p in rows) for rows in paired.values()
        )
        plans = dict(frame_budget=common_budget)
        for key, rows in dict(**paired, all=admitted).items():
            plans[key] = {
                "sources": [str(path.resolve()) for r, path in rows],
                "recovery_episodes": sum(bool(r["disturbance_m"]) for r, path in rows),
            }
        (args.output / "train-lists.json").write_text(json.dumps(plans, indent=2))


if __name__ == "__main__":
    main()
