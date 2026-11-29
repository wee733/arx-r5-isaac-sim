"""Validate source-isolated LeRobot exports before constructing a training mixture."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path


def load_mixture(manifest: Path):
    entries = json.loads(manifest.read_text())["datasets"]
    if not entries:
        raise ValueError("training mixture is empty")
    mixtures, roots, sources = [], set(), set()
    contract = None
    for entry in entries:
        path = (manifest.parent / entry["path"]).resolve(strict=True)
        weight = entry["weight"]
        if (
            entry["domain"] not in {"sim", "dagger", "real"}
            or not math.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError(f"invalid domain or sampling weight for {path}")
        if path in roots:
            raise ValueError(f"repeated dataset: {path}")
        roots.add(path)
        info = json.loads((path / "meta/info.json").read_text())
        audit = json.loads((path / "meta/audit.json").read_text())
        clips = audit["episodes"]
        if (
            info["codebase_version"] != "v2.1"
            or set(info["splits"]) != {"train"}
            or audit["split"] != "training"
            or audit["clips"] != info["total_episodes"]
            or audit["clips"] != len(clips)
            or not clips
        ):
            raise ValueError(f"training-only audited LeRobot v2.1 required: {path}")
        intervals = defaultdict(list)
        for clip in clips:
            start, stop = clip["source_interval"]
            if not (
                type(start) is int and type(stop) is int and 0 <= start < stop <= clip["frames"]
            ):
                raise ValueError(f"invalid source interval in {path}: {start}, {stop}")
            intervals[clip["source_sha256"]].append((start, stop))
        if len(intervals) != audit["accepted"] or sources.intersection(intervals):
            raise ValueError(f"source count differs or source repeats across datasets: {path}")
        for source, spans in intervals.items():
            ordered = sorted(spans)
            if any(b[0] < a[1] for a, b in zip(ordered, ordered[1:])):
                raise ValueError(f"overlapping supervised clips from {source}: {ordered}")
        sources.update(intervals)
        modalities = json.loads((path / "meta/modality.json").read_text())
        signature = (info["fps"], info["features"], modalities)
        if mixtures and contract != signature:
            raise ValueError(
                f"dataset observation, video, action or timing contract differs: {path}"
            )
        contract = signature
        mixtures.append(
            {"dataset_paths": [str(path)], "embodiment_tag": "new_embodiment", "mix_ratio": weight}
        )
    return mixtures
