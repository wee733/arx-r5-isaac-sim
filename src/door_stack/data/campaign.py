"""Preregister a narrow subset and space-filling order inside the training box."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np


def order(stations):
    cfg = stations["config"]
    training = stations["stations"]["training"]
    box = np.array(cfg["bounds"]["training"])
    bins = defaultdict(list)
    narrow = []
    for row in training:
        offset = np.asarray(row["offset"])
        if np.linalg.norm(offset[:2]) <= cfg["narrow_training_radius_m"]:
            narrow.append(row)
        else:
            cell = tuple(np.floor(4 * (offset - box[:, 0]) / (box[:, 1] - box[:, 0])).astype(int))
            bins[cell].append(row)
    # Interleave cells so that early rejections do not concentrate a partial run.
    keys = list(bins)
    rng = np.random.default_rng(cfg["rng_seeds"]["training"])
    rng.shuffle(keys)
    wide = [
        bins[k][j] for j in range(max(map(len, bins.values()))) for k in keys if j < len(bins[k])
    ]
    schedule = []
    for group, pool in (("narrow", narrow), ("continuous", wide)):
        for idx, row in enumerate(pool):
            schedule.append(
                dict(
                    source_id=row["source"],
                    seed=8731 + int(row["source"].split("_")[-1]),
                    disturbance_m=0.045 if idx % 5 == 0 else 0.0,
                    coverage=group,
                )
            )
    return schedule


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--stations", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with a.output.open("x") as f:
        json.dump(order(json.loads(a.stations.read_text())), f, indent=2)


if __name__ == "__main__":
    main()
