"""Export paired expert labels and executed actions to a LeRobot v2.1 split."""

import argparse
import fcntl
from io import BytesIO
import json
import os
from pathlib import Path
from shutil import copyfile
import tempfile

import av
import h5py
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from .auditor import columns, file_digest, require_substeps
from .task import TASK
from .lineage import SUBSTEP_FILES, archive_parents, check_lineage

POSE_NAMES = ["x_m", "y_m", "z_m", "rx_rad", "ry_rad", "rz_rad", "finger_m"]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def stats(value):
    return {
        name: fn(value, axis=0).tolist()
        for name, fn in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max))
    } | {"count": [len(value)]}


def video(frames, path, fps, start, stop):
    if frames.attrs["encoding"] != "jpeg":
        raise ValueError("expected JPEG-encoded RGB observations")
    w, h = int(frames.attrs["width"]), int(frames.attrs["height"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        stream.options = {"crf": "18", "preset": "veryfast", "threads": "2"}
        for index in range(start, stop):
            with Image.open(BytesIO(frames[index].tobytes())) as sample:
                if sample.size != (w, h) or sample.mode != "RGB":
                    raise ValueError("JPEG dimensions or RGB channels changed")
                frame = av.VideoFrame.from_image(sample)
                for packet in stream.encode(frame):
                    container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(path)) as check:
        (channel,) = check.streams.video
        if channel.average_rate != fps or sum(1 for _ in check.decode(channel)) != stop - start:
            raise ValueError("encoded frame count/rate mismatch")
    return {
        "dtype": "video",
        "shape": [h, w, 3],
        "names": ["height", "width", "channels"],
        "info": {
            "video.height": h,
            "video.width": w,
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.fps": fps,
            "video.channels": 3,
            "video.is_depth_map": False,
            "has_audio": False,
        },
    }


def export(paths, stations, split, output, *, parent_sources=()):
    if len(set(p.resolve() for p in paths)) != len(paths) or not paths or output.exists():
        raise ValueError("unique inputs and a fresh output are required")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(stations.read_text())
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=output.name + ".") as scratch:
        out = Path(scratch) / "dataset"
        meta = out / "meta"
        meta.mkdir(parents=True)
        parents = archive_parents(out, parent_sources, manifest, split)
        episodes, audits, per_episode = [], [], []
        features = {}
        offset = 0
        values = {"action": [], "executed_action": [], "observation.state": []}
        known_sources = set()
        source_receipts, local_sources, clip_files = {}, {}, []
        for path in paths:
            receipt = json.loads((path.parent / "replay.json").read_text())
            with h5py.File(path) as source, np.load(path.parent / "replay.npz") as replay:
                ep = source["episode"]
                if ep.attrs["env_name"] != "DoorStack-Fixed-v0":
                    raise ValueError(
                        "fixed-base training export requires a fixed workcell recording"
                    )
                state, supervised, executed, audit = columns(ep, manifest, receipt, replay)
                fps, n = audit["fps"], len(state)
                if audit["split"] != split or (audits and audits[0]["fps"] != fps):
                    raise ValueError("requested partition or control frequency differs")
                audithash = receipt["source_hdf5_sha256"]
                if audithash in known_sources:
                    raise ValueError("duplicate source bytes")
                known_sources.add(audithash)
                local_sources[audithash] = str(path.resolve())
                substeps = out / "provenance/replays" / audithash
                substeps.mkdir(parents=True)
                for name in SUBSTEP_FILES:
                    copyfile(path.parent / name, substeps / name)
                require_substeps(substeps, receipt, fps)
                source_receipts[audithash] = {
                    "condition": str(ep.attrs["condition"]),
                    "source": json.loads((path.parent / "result.json").read_text()),
                    "replay": receipt,
                    "trace_sha256": file_digest(path.parent / "replay.npz"),
                    "substeps_sha256": file_digest(substeps / "replay_120hz.json"),
                    "parent_sha256": str(ep.attrs["parent_episode_sha256"])
                    if audit["parent_source_ids"]
                    else None,
                }
                audit["source_sha256"] = audithash
                labels = ep["expert_label_valid"][:]
                changes = np.flatnonzero(np.diff(np.r_[False, labels, False]))
                for start, stop in changes.reshape(-1, 2).tolist():
                    n, i = stop - start, len(episodes)
                    for name in ("ego", "wrist"):
                        key = f"observation.images.{name}"
                        frames = ep[f"obs_pre/{name}_rgb"]
                        if len(frames) != audit["frames"]:
                            raise ValueError("camera length differs from action count")
                        feature = video(
                            frames,
                            out / f"videos/chunk-{i // 1000:03d}/{key}/episode_{i:06d}.mp4",
                            fps,
                            start,
                            stop,
                        )
                        if i and features[key] != feature:
                            raise ValueError("camera specification differs")
                        features[key] = feature
                    numeric = {
                        "observation.state": state[start:stop],
                        "action": supervised[start:stop],
                        "executed_action": executed[start:stop],
                    }
                    fields = {
                        key: pa.array(arr.tolist(), type=pa.list_(pa.float32(), arr.shape[1]))
                        for key, arr in numeric.items()
                    }
                    for key, arr in numeric.items():
                        values[key].append(arr)
                    fields.update(
                        timestamp=np.arange(n, dtype="float32") / fps,
                        frame_index=np.arange(n),
                        episode_index=np.full(n, i),
                        index=np.arange(offset, offset + n),
                        task_index=np.zeros(n, dtype="int64"),
                        phase_id=ep["phase_id"][start:stop].astype("int64"),
                        recovery_label_valid=ep["recovery_label_valid"][start:stop].astype("bool"),
                    )
                    fields["annotation.human.task_description"] = fields["task_index"]
                    dest = out / f"data/chunk-{i // 1000:03d}/episode_{i:06d}.parquet"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    pq.write_table(pa.table(fields), dest)
                    decoded = pq.read_table(dest, columns=["action", "executed_action"])
                    for key in ("action", "executed_action"):
                        np.testing.assert_array_equal(decoded[key].to_pylist(), numeric[key])
                    per_episode.append(
                        {
                            "episode_index": i,
                            "stats": {key: stats(arr) for key, arr in numeric.items()},
                        }
                    )
                    episodes.append(dict(episode_index=i, tasks=[TASK], length=n))
                    audits.append(dict(audit, source_interval=[start, stop]))
                    chunk = f"chunk-{i // 1000:03d}"
                    clip_files.append(
                        {
                            "parquet": file_digest(dest),
                            "wrist": file_digest(
                                out
                                / f"videos/{chunk}/observation.images.wrist/episode_{i:06d}.mp4"
                            ),
                            "ego": file_digest(
                                out / f"videos/{chunk}/observation.images.ego/episode_{i:06d}.mp4"
                            ),
                        }
                    )
                    offset += n
        check_lineage(audits, source_receipts, parents)
        for key in values:
            names = POSE_NAMES + (
                [f"joint{i}_rad" for i in range(1, 7)] if key == "observation.state" else []
            )
            features[key] = {"dtype": "float32", "shape": [len(names)], "names": names}
        for key in (
            "timestamp",
            "frame_index",
            "episode_index",
            "index",
            "task_index",
            "phase_id",
            "annotation.human.task_description",
            "recovery_label_valid",
        ):
            dtype = {"timestamp": "float32", "recovery_label_valid": "bool"}.get(key, "int64")
            features[key] = {"dtype": dtype, "shape": [1], "names": None}
        for name, rows in (
            ("episodes", episodes),
            ("episodes_stats", per_episode),
            ("tasks", [{"task_index": 0, "task": TASK}]),
        ):
            (meta / (name + ".jsonl")).write_text(
                "".join(json.dumps(x, allow_nan=False) + "\n" for x in rows)
            )
        write_json(
            meta / "stats.json", {key: stats(np.concatenate(arr)) for key, arr in values.items()}
        )
        write_json(
            meta / "modality.json",
            {
                "state": {
                    "eef": {"start": 0, "end": 6},
                    "gripper": {"start": 6, "end": 7},
                    "joints": {"start": 7, "end": 13},
                },
                "action": {"eef": {"start": 0, "end": 6}, "gripper": {"start": 6, "end": 7}},
                "video": {
                    key: {"original_key": f"observation.images.{key}"} for key in ("ego", "wrist")
                },
                "annotation": {
                    "human.task_description": {"original_key": "annotation.human.task_description"}
                },
            },
        )
        write_json(
            meta / "info.json",
            dict(
                codebase_version="v2.1",
                robot_type="arx_r5a_fixed",
                fps=fps,
                total_episodes=len(episodes),
                total_frames=offset,
                total_tasks=1,
                total_videos=len(episodes) * 2,
                total_chunks=(len(episodes) + 999) // 1000,
                chunks_size=1000,
                splits={("train" if split == "training" else split): f"0:{len(episodes)}"},
                features=features,
                data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            ),
        )
        pose = np.array([a["station_offset"] for a in audits])
        write_json(
            meta / "audit.json",
            dict(
                split=split,
                accepted=len(known_sources),
                clips=len(audits),
                distinct_stations=len(np.unique(pose, axis=0)),
                min_offset=pose.min(axis=0).tolist(),
                max_offset=pose.max(axis=0).tolist(),
                episodes=audits,
            ),
        )
        write_json(
            meta / "source_receipts.json",
            {
                "version": 3,
                "parents": parents,
                "stations_sha256": file_digest(stations),
                "sources": source_receipts,
                "clips": clip_files,
            },
        )
        # Paths to the local raw experiments stay outside the portable dataset.
        source_index = Path(scratch) / "sources.json"
        write_json(source_index, local_sources)
        parent_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(parent_fd, fcntl.LOCK_EX)
            if output.exists():
                raise FileExistsError(output)
            source_index.replace(output.with_name(output.name + ".sources.json"))
            out.rename(output)
        finally:
            os.close(parent_fd)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--stations", type=Path, required=True)
    parser.add_argument("--split", choices=["training", "development", "sealed"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--parent-source",
        type=Path,
        action="append",
        default=[],
        help="retained physical parent HDF5, excluded from supervised clips",
    )
    parser.add_argument("episodes", type=Path, nargs="+")
    args = parser.parse_args()
    export(
        args.episodes, args.stations, args.split, args.output, parent_sources=args.parent_source
    )
