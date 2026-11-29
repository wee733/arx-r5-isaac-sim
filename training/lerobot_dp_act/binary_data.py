"""Audited source and camera windows shared by the binary ACT training rounds."""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from door_stack.data.auditor import file_digest
from door_stack.data.fingerprint import fingerprint
from training.common.mixer import load_mixture

from .act import HEIGHT, WIDTH
from .binary_act import CAMERAS, binary_labels
from .relative import relative_chunks
from .train import videos


def video_cache(dataset, relative, size, cache):
    target = cache / (file_digest(dataset / relative) + ".npy")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            tmp = Path(directory) / target.name
            frames = videos(dataset, relative, size, tmp)
            frames.flush()
            del frames
            tmp.replace(target)
    images = np.load(target, mmap_mode="r", allow_pickle=False)
    if images.shape != (size, HEIGHT, WIDTH, 3) or images.dtype != np.uint8:
        raise ValueError(f"invalid decoded frame cache for {relative}")
    return images


def validation_station(offset, seed):
    # The same geometry stays on the same side when future DAgger rounds add sources.
    key = np.asarray(offset, dtype="<f8")
    if key.shape != (3,) or not np.isfinite(key).all():
        raise ValueError("invalid training station geometry")
    digest = hashlib.sha256(str(seed).encode() + key.tobytes()).digest()
    return int.from_bytes(digest[:8], "little") % 10 == 0


def load_corpus(dataset, mixture, cache, history, seed):
    if mixture is None:
        entries = [(dataset.resolve(strict=True), 1.0, "sim")]
    else:
        entries = [
            (Path(row["dataset_paths"][0]), row["mix_ratio"], definition["domain"])
            for row, definition in zip(
                load_mixture(mixture), json.loads(mixture.read_text())["datasets"], strict=True
            )
        ]
    cache.mkdir(parents=True, exist_ok=True)
    clips, descriptions, train_groups, validation_groups = [], [], [], []
    train_sources, validation_sources = set(), set()
    fps = None
    for root, weight, domain in entries:
        info = json.loads((root / "meta/info.json").read_text())
        audit = json.loads((root / "meta/audit.json").read_text())
        rows = audit["episodes"]
        if (
            audit["accepted"] != len({row["source_sha256"] for row in rows})
            or audit["split"] != "training"
            or not rows
            or info["codebase_version"] != "v2.1"
            or info["splits"] != {"train": f"0:{len(rows)}"}
            or not len(rows) == info["total_episodes"] == audit["clips"]
        ):
            raise ValueError(f"expected a training-only LeRobot v2.1 export: {root}")
        if info["fps"] not in (15, 30) or (fps is not None and info["fps"] != fps):
            raise ValueError("incompatible training frame rates")
        fps = info["fps"]
        horizon = round(fps * 8 / 15)
        train_windows, validation_windows = [], []
        for i, row in enumerate(rows):
            context = {"episode_chunk": i // info["chunks_size"], "episode_index": i}
            if row["split"] != "training":
                raise ValueError("nontraining episode in training package")
            table = pq.read_table(
                root / info["data_path"].format(**context), columns=["observation.state", "action"]
            )
            state, action = (
                np.asarray(table[k].to_pylist(), np.float32) for k in table.column_names
            )
            start, stop = row["source_interval"]
            size = stop - start
            if (
                state.shape != (size, 13)
                or action.shape != (size, 7)
                or size < 1
                or not np.isfinite(state).all()
                or not np.isfinite(action).all()
            ):
                raise ValueError(f"invalid state or action in {root}, clip {i}")
            action[:, 6] = binary_labels(action[:, 6])
            relative, pad = relative_chunks(state, action, horizon)
            images = {
                camera: video_cache(
                    root,
                    info["video_path"].format(**context, video_key="observation.images." + camera),
                    size,
                    cache,
                )
                for camera in CAMERAS
            }
            validation = validation_station(row["station_offset"], seed)
            windows = validation_windows if validation else train_windows
            (validation_sources if validation else train_sources).add(row["source_sha256"])
            # A split supervision interval has no preceding RGB for its first anchor.
            first = int(history == 2 and start > 0)
            windows.extend((len(clips), frame) for frame in range(first, size))
            clips.append((state, relative, pad, images))
        train_groups.append(np.asarray(train_windows, dtype=np.int64).reshape(-1, 2))
        validation_groups.append(np.asarray(validation_windows, dtype=np.int64).reshape(-1, 2))
        descriptions.append(
            {
                "fingerprint": fingerprint(root),
                "weight": weight,
                "domain": domain,
                "sources": sorted({r["source_sha256"] for r in rows}),
            }
        )
    if train_sources & validation_sources or not train_sources or not validation_sources:
        raise ValueError("fit and validation require nonempty disjoint source and station sets")
    if any(not len(group) for group in train_groups):
        raise ValueError("a training mixture entry has no fit windows")
    return (
        clips,
        train_groups,
        validation_groups,
        descriptions,
        sorted(train_sources),
        sorted(validation_sources),
        fps,
    )
