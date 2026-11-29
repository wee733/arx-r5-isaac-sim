"""Bind expanded training data to an already qualified canary cohort and its raw PhysX evidence."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from .auditor import check_physics_receipt, file_digest, require_substeps
from .fingerprint import fingerprint
from .lineage import check_lineage, read_parent, verify_parent_bytes


def read(path):
    return json.loads(path.read_text())


def clip_paths(root, i):
    chunk, ep = f"chunk-{i // 1000:03d}", f"episode_{i:06d}"
    return {
        "parquet": root / "data" / chunk / f"{ep}.parquet",
        **{
            k: root / "videos" / chunk / f"observation.images.{k}" / f"{ep}.mp4"
            for k in ("ego", "wrist")
        },
    }


def inspect(root, stations, station_hash, *, verify_parent_physics=False):
    info, audit, receipts = [
        read(root / "meta" / name) for name in ("info.json", "audit.json", "source_receipts.json")
    ]
    sources, rows, files = receipts["sources"], audit["episodes"], receipts["clips"]
    if (
        receipts["version"] != 3
        or receipts["stations_sha256"] != station_hash
        or audit["split"] != "training"
        or info["splits"] != {"train": f"0:{len(rows)}"}
        or info["codebase_version"] != "v2.1"
        or info["robot_type"] != "arx_r5a_fixed"
        or info["fps"] != 30
        or info["total_episodes"] != len(rows)
        or audit["clips"] != len(rows)
        or len(files) != len(rows)
        or len(sources) != audit["accepted"]
        or not rows
    ):
        raise ValueError(f"expanded training package metadata differs at {root}")
    clips, by_source = {}, defaultdict(list)
    allowed = {s["source"]: s["offset"] for s in stations["stations"]["training"]}
    for i, (row, expected_bytes) in enumerate(zip(rows, files, strict=True)):
        source = row["source_sha256"]
        start, stop = row["source_interval"]
        if not (type(start) is int and type(stop) is int and 0 <= start < stop <= row["frames"]):
            raise ValueError("invalid supervised interval")
        if (
            row["split"] != "training"
            or row["fps"] != info["fps"]
            or row["source_id"] not in allowed
            or allowed[row["source_id"]] != row["station_offset"]
            or any(parent not in allowed for parent in row["parent_source_ids"])
        ):
            raise ValueError("unregistered training station, parent or sampling rate")
        evidence = sources[source]
        for result in (evidence["source"], evidence["replay"]):
            check_physics_receipt(result, row["frames"], row["fps"])
            if (
                result["condition"] != evidence["condition"]
                or result["reset_seed"] != row["reset_seed"]
                or result["station_offset"] != row["station_offset"]
            ):
                raise ValueError("replay control, geometry or reset differs")
        replay = evidence["replay"]
        if (
            evidence["condition"] != "B"
            or replay["source_hdf5_sha256"] != source
            or replay["action_source"] != "decoded_export"
        ):
            raise ValueError("training source did not replay its qualified B control")
        paths = clip_paths(root, i)
        if {k: file_digest(p) for k, p in paths.items()} != expected_bytes:
            raise ValueError(f"exported clip bytes changed: {source} [{start}, {stop})")
        key = (source, start, stop)
        if key in clips:
            raise ValueError("duplicate supervised interval")
        clips[key] = (row, paths)
        by_source[source].append(key)
    if set(by_source) != set(sources):
        raise ValueError("missing source clip or replay receipt")
    replays = root / "provenance/replays"
    if {p.name for p in replays.iterdir()} != set(sources):
        raise ValueError("registered sources and packaged physical replays differ")
    for source, evidence in sources.items():
        directory = replays / source
        if file_digest(directory / "replay_120hz.json") != evidence["substeps_sha256"]:
            raise ValueError("independent 120 Hz replay receipt changed after export")
        require_substeps(directory, evidence["replay"], info["fps"])
    for sha, keys in by_source.items():
        ordered = sorted(keys)
        if any(b[1] < a[2] for a, b in zip(ordered, ordered[1:])):
            raise ValueError("overlapping supervised intervals")
    parents = receipts["parents"]
    archived = root / "provenance/parents"
    if {p.name for p in archived.glob("*")} != set(parents):
        raise ValueError("unregistered or absent physical parent directory")
    for parent, evidence in parents.items():
        if len(parent) != 64 or any(c not in "0123456789abcdef" for c in parent):
            raise ValueError("invalid external parent digest")
        file = root / "provenance/parents" / parent / "episode.h5"
        verify_parent_bytes(file.parent, evidence, allowed, parent, info["fps"])
        if verify_parent_physics and evidence != read_parent(file, stations, "training"):
            raise ValueError(
                "external parent differs from its physical replay, controller or digest"
            )
    check_lineage(rows, sources, parents)
    signature = [info[k] for k in ("fps", "features", "robot_type", "codebase_version")]
    signature.extend((read(root / "meta/modality.json"), (root / "meta/tasks.jsonl").read_text()))
    return signature, sources, clips, by_source, parents


def verify_raw(path, keys, clips, evidence, stations, fps):
    """Repeat the physical audit and deterministically rebuild each additional RGB clip."""
    import h5py
    from .auditor import columns
    from .exporter import video

    replay = read(path.parent / "replay.json")
    if (
        replay != evidence["replay"]
        or read(path.parent / "result.json") != evidence["source"]
        or file_digest(path.parent / "replay.npz") != evidence["trace_sha256"]
        or file_digest(path.parent / "replay_120hz.json") != evidence["substeps_sha256"]
    ):
        raise ValueError("expanded evidence differs from the raw physics experiment")
    require_substeps(path.parent, replay, fps)
    with (
        h5py.File(path) as recording,
        np.load(path.parent / "replay.npz", allow_pickle=False) as trace,
    ):
        ep = recording["episode"]
        state, target, executed, audit = columns(ep, stations, replay, trace)
        if ep.attrs["condition"] != evidence["condition"]:
            raise ValueError("raw controller differs from expansion receipt")
        if (
            audit["parent_source_ids"]
            and ep.attrs["parent_episode_sha256"] != evidence["parent_sha256"]
        ):
            raise ValueError("raw parent differs from the expanded source lineage")
        labels = ep["expert_label_valid"][:]
        spans = np.flatnonzero(np.diff(np.r_[False, labels, False])).reshape(-1, 2).tolist()
        if sorted([start, stop] for _, start, stop in keys) != spans:
            raise ValueError("missing or altered raw supervision intervals")
        with TemporaryDirectory() as scratch:
            for sha, start, stop in keys:
                row, paths = clips[sha, start, stop]
                if row != dict(audit, source_sha256=sha, source_interval=[start, stop]):
                    raise ValueError("expanded audit differs from original raw columns")
                table = pq.read_table(paths["parquet"])
                n = stop - start
                expected = {
                    "observation.state": state[start:stop],
                    "action": target[start:stop],
                    "executed_action": executed[start:stop],
                    "phase_id": ep["phase_id"][start:stop],
                    "recovery_label_valid": ep["recovery_label_valid"][start:stop],
                    "timestamp": np.arange(n, dtype="float32") / fps,
                    "frame_index": np.arange(n),
                }
                for column, values in expected.items():
                    np.testing.assert_array_equal(table[column].to_pylist(), values)
                for camera in ("wrist", "ego"):
                    regenerated = Path(scratch) / f"{camera}.mp4"
                    video(ep[f"obs_pre/{camera}_rgb"], regenerated, fps, start, stop)
                    if file_digest(regenerated) != file_digest(paths[camera]):
                        raise ValueError(f"{camera} video differs from the raw rollout")


def check(qualified, expanded, stations_path, raw_index=None):
    stations, station_hash = read(stations_path), file_digest(stations_path)
    old_contract, old, old_clips, old_keys, old_parents = inspect(
        qualified, stations, station_hash, verify_parent_physics=raw_index is not None
    )
    contract, new, clips, new_keys, new_parents = inspect(
        expanded, stations, station_hash, verify_parent_physics=raw_index is not None
    )
    if old_contract != contract or not set(old) < set(new):
        raise ValueError(
            "expansion needs a strict source superset with the same robot, camera and action contract"
        )
    if any(k not in new_parents or v != new_parents[k] for k, v in old_parents.items()):
        raise ValueError("expansion changed an external physical parent of the qualified cohort")
    for sha in old:
        if old[sha] != new[sha] or set(old_keys[sha]) != set(new_keys[sha]):
            raise ValueError("expansion changed a qualified source or its supervised intervals")
    for key, (old_row, old_paths) in old_clips.items():
        row, paths = clips[key]
        if row != old_row or any(
            file_digest(old_paths[k]) != file_digest(paths[k]) for k in ("ego", "wrist")
        ):
            raise ValueError("expanded dataset changed an original clip or parent lineage")
        # Episode renumbering and global row offsets may change when additional files are interleaved.
        omit = ["episode_index", "index"]
        if (
            not pq.read_table(old_paths["parquet"])
            .drop(omit)
            .equals(pq.read_table(paths["parquet"]).drop(omit))
        ):
            raise ValueError("expanded dataset changed a qualified observation or label")
    added = sorted(set(new) - set(old))
    old_sites = {row["source_id"] for row, _ in old_clips.values()}
    new_sites = {clips[key][0]["source_id"] for sha in added for key in new_keys[sha]} - old_sites
    if not new_sites:
        raise ValueError("expansion added no new preregistered training stations")
    if raw_index is not None:
        raw_paths = read(raw_index)
        for sha in added:
            raw = (raw_index.parent / raw_paths[sha]).resolve(strict=True)
            verify_raw(raw, new_keys[sha], clips, new[sha], stations, contract[0])
    return dict(
        version=1,
        qualified_sha256=fingerprint(qualified),
        expanded_sha256=fingerprint(expanded),
        stations_sha256=station_hash,
        physical_parent_sha256=sorted(new_parents),
        qualified_sources=len(old),
        expanded_sources=len(new),
        added_source_sha256=added,
        added_station_ids=sorted(new_sites),
        controller="B",
        fps=contract[0],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("qualified", "expanded", "stations"):
        p.add_argument("--" + key, type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--raw-source-index", type=Path)
    mode.add_argument("--verify-receipt", type=Path)
    args = p.parse_args()
    receipt = check(args.qualified, args.expanded, args.stations, args.raw_source_index)
    if args.verify_receipt and receipt != read(args.verify_receipt):
        raise ValueError("expanded package differs from the locally raw-audited release")
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
