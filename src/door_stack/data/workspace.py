"""Freeze station geometry and source namespaces before any acquisition."""

import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import yaml


def freeze(config: Path, output: Path):
    cfg = yaml.safe_load(config.read_text())
    groups = ("training", "development", "sealed")
    boxes = {key: np.asarray(cfg["bounds"][key], float) for key in groups}
    for key, box in boxes.items():
        if box.shape != (3, 2) or not np.isfinite(box).all() or np.any(box[:, 0] >= box[:, 1]):
            raise ValueError(f"invalid geometric region for {key}")
    for a, b in itertools.combinations(boxes.values(), 2):
        if not np.any((a[:, 1] < b[:, 0]) | (b[:, 1] < a[:, 0])):
            raise ValueError("split regions touch or intersect")
    if len(set(cfg["source_prefix"][k] for k in groups)) != len(groups):
        raise ValueError("source namespace reused across splits")
    manifest = dict(config=cfg, stations={})
    for key, box in boxes.items():
        rng = np.random.default_rng(cfg["rng_seeds"][key])
        poses = rng.uniform(box[:, 0], box[:, 1], (cfg["station_count"][key], 3))
        manifest["stations"][key] = [
            dict(source=f"{cfg['source_prefix'][key]}_{i:04d}", offset=pose.tolist())
            for i, pose in enumerate(poses)
        ]
    with output.open("x") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.config, args.output)
