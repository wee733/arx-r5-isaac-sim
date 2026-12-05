"""Bind retained parent demonstrations to their measured source and independent replay."""

import json
from shutil import copyfile

import numpy as np

from .auditor import check_physics_receipt, columns, require_substeps
from .fingerprint import file_digest

SUBSTEP_FILES = ("replay_120hz.json", "replay_120hz.npz")
PARENT_FILES = ("episode.h5", "wire_actions.npy", "result.json", "replay.json", "replay.npz", *SUBSTEP_FILES)


def read_parent(path, stations, split):
    import h5py

    directory = path.parent
    replay = json.loads((directory / "replay.json").read_text())
    with (
        h5py.File(path) as recording,
        np.load(directory / "replay.npz", allow_pickle=False) as trace,
    ):
        episode = recording["episode"]
        _, _, _, audit = columns(episode, stations, replay, trace)
        require_substeps(directory, replay, audit["fps"])
        if audit["split"] != split or episode.attrs["env_name"] != "DoorStack-Fixed-v0":
            raise ValueError("parent demonstration belongs to a different workcell or partition")
        for physical in (json.loads((directory / "result.json").read_text()), replay):
            if (
                physical["station_offset"] != audit["station_offset"]
                or physical["reset_seed"] != audit["reset_seed"]
                or physical["condition"] != episode.attrs["condition"]
            ):
                raise ValueError(
                    "external parent geometry, reset or controller differs from its raw HDF5"
                )
        return {
            "source_id": audit["source_id"],
            "parent_source_ids": audit["parent_source_ids"],
            "source_sha256": replay["source_hdf5_sha256"],
            "parent_sha256": str(episode.attrs["parent_episode_sha256"])
            if audit["parent_source_ids"]
            else None,
            "condition": str(episode.attrs["condition"]),
            "fps": audit["fps"],
            "station_offset": audit["station_offset"],
            "reset_seed": audit["reset_seed"],
            "files": {
                name: file_digest(path if name == "episode.h5" else directory / name)
                for name in PARENT_FILES
            },
        }


def verify_parent_bytes(directory, evidence, allowed, sha, fps):
    files = {name: file_digest(directory / name) for name in PARENT_FILES}
    if (
        set(p.name for p in directory.iterdir()) != set(PARENT_FILES)
        or files != evidence["files"]
        or files["episode.h5"] != sha
        or evidence["source_sha256"] != sha
        or evidence["condition"] != "B"
        or allowed[evidence["source_id"]] != evidence["station_offset"]
        or evidence["fps"] != fps
    ):
        raise ValueError(
            "external parent differs from its archived physics files or registered station"
        )
    replay = json.loads((directory / "replay.json").read_text())
    require_substeps(directory, replay, fps)
    if (
        replay["source_hdf5_sha256"] != sha
        or replay["exported_action_sha256"] != files["wire_actions.npy"]
        or replay["action_source"] != "decoded_export"
    ):
        raise ValueError("external parent replay used different recorded input")
    for result in (json.loads((directory / "result.json").read_text()), replay):
        check_physics_receipt(result, replay["frames"], fps)
        if (
            result["condition"] != evidence["condition"]
            or result["reset_seed"] != evidence["reset_seed"]
            or result["station_offset"] != evidence["station_offset"]
        ):
            raise ValueError("external parent geometry, controller or reset changed")


def archive_parents(root, paths, stations, split):
    parents = {}
    for path in paths:
        info = read_parent(path, stations, split)
        sha = info["source_sha256"]
        directory = root / "provenance/parents" / sha
        directory.mkdir(parents=True)
        for name in PARENT_FILES:
            source = path if name == "episode.h5" else path.parent / name
            copyfile(source, directory / name)
            if file_digest(directory / name) != info["files"][name]:
                raise ValueError(f"physical parent input changed while copying: {name}")
        parents[sha] = info
    return parents


def check_lineage(rows, sources, parents):
    """Every edge must resolve to one matching training station and an acyclic physical ancestor."""
    table = {
        k: (p["source_id"], p["parent_source_ids"], p["parent_sha256"]) for k, p in parents.items()
    }
    if set(table) & set(sources):
        raise ValueError("a training source was also supplied as an external parent")
    for row in rows:
        sha = row["source_sha256"]
        entry = (row["source_id"], row["parent_source_ids"], sources[sha]["parent_sha256"])
        if sha in table and table[sha] != entry:
            raise ValueError("clips of one physical episode have inconsistent lineage")
        table[sha] = entry
    required = set()
    for key in sources:
        node, trail = key, set()
        while True:
            if node in trail:
                raise ValueError("physical parent lineage contains a cycle")
            trail.add(node)
            source_id, parent_ids, parent_sha = table[node]
            if parent_sha is None and not parent_ids:
                break
            if (
                parent_sha not in table
                or parent_ids != [table[parent_sha][0]]
                or source_id in parent_ids
            ):
                raise ValueError("missing or mismatched parent episode")
            required.add(parent_sha)
            node = parent_sha
    if set(parents) - required:
        raise ValueError("unused external parent was supplied")
