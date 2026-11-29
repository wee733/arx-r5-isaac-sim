"""Package a trained ACT with a two-command gripper decoder derived from its training labels."""

import argparse
import json
from collections import Counter
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from door_stack.contracts.pose_codec import POSE_NAMES
from door_stack.data.auditor import file_digest
from door_stack.data.fingerprint import directory_digest, fingerprint

ALGORITHM = "nearest-demonstrated-gripper/v1"
MANIFEST = "gripper.json"
BASE_FILES = {"training.json", "act.safetensors"}


def read(path):
    return json.loads(path.read_text())


def check_files(root, expected):
    entries = list(root.iterdir())
    if {p.name for p in entries} != expected or any(
        not p.is_file() or p.is_symlink() for p in entries
    ):
        raise ValueError(f"unexpected checkpoint contents in {root}")


def endpoints(values):
    pair = np.asarray(values, dtype=np.float64)
    if pair.shape != (2,) or not 0 <= pair[0] < pair[1] <= 0.044:
        raise ValueError("expected two distinct ordered gripper commands in [0, 0.044] m")
    return pair


def decode(raw, commands):
    """Return a fresh 7D action or chunk, preserving its six pose coordinates."""
    lower, upper = endpoints(commands)
    action = np.asarray(raw)
    if (
        action.ndim not in (1, 2)
        or action.shape[-1] != 7
        or not action.size
        or action.dtype not in (np.float32, np.float64)
        or not np.isfinite(action).all()
    ):
        raise ValueError("expected finite floating-point 7D actions")
    result = action.copy()
    result[..., 6] = np.where(
        action[..., 6].astype(np.float64) <= (lower + upper) / 2, lower, upper
    )
    return result


def validate(checkpoint):
    check_files(checkpoint, BASE_FILES | {MANIFEST})
    manifest = read(checkpoint / MANIFEST)
    training = read(checkpoint / "training.json")
    levels = endpoints(manifest["commands_m"])
    provenance = [
        manifest[key] for key in ("parent_checkpoint", "train_lists_sha256", "stations_sha256")
    ]
    for sha, row in manifest["sources"].items():
        provenance.extend((sha, row["wire_sha256"], row["trace_sha256"]))
    if manifest["group"] not in ("narrow", "continuous", "all") or any(
        len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha) for sha in provenance
    ):
        raise ValueError("invalid decoder provenance")
    if (
        manifest["algorithm"] != ALGORITHM
        or manifest["midpoint_tie"] != "smaller"
        or training["backend"] != "lerobot_act"
        or manifest["training_json_sha256"] != file_digest(checkpoint / "training.json")
        or manifest["weights_sha256"] != file_digest(checkpoint / "act.safetensors")
        or manifest["weights_sha256"] != training["weights_sha256"]
        or manifest["dataset_fingerprint"] != training["training_dataset_fingerprint"]
    ):
        raise ValueError("decoder algorithm, weights or training provenance differs")
    counts = [0, 0]
    sources = manifest["sources"]
    if set(sources) != set(training["training_sources"]) or len(sources) != training["sources"]:
        raise ValueError("decoder source identities differ from ACT training")
    for sha, row in sources.items():
        per_source = row["counts"]
        if (
            row["source_id"] != training["training_sources"][sha]["source_id"]
            or len(per_source) != 2
            or any(type(c) is not int or c < 0 for c in per_source)
            or sum(per_source) == 0
        ):
            raise ValueError("invalid decoder source or gripper counts")
        for i in range(2):
            counts[i] += per_source[i]
    if (
        counts != manifest["counts"]
        or min(counts) <= 0
        or sum(counts) != manifest["supervised_frames"]
    ):
        raise ValueError("decoder frame totals differ from source counts")
    return levels


def load(checkpoint, horizon):
    from .act import load as load_act

    levels = validate(checkpoint)
    predict = load_act(checkpoint, horizon)

    def predict_discrete(obs):
        return decode(predict(obs), levels)

    return predict_discrete


def label_counts(dataset, training, stations, group):
    import h5py
    import pyarrow.parquet as pq

    from door_stack.data.expansion import inspect

    from .experiment import verify_source_files

    verify_source_files(group, file_digest)
    contract, receipts, clips, _, _ = inspect(dataset, read(stations), file_digest(stations))
    if contract[1]["action"] != {"dtype": "float32", "shape": [7], "names": POSE_NAMES}:
        raise ValueError("dataset must contain 7D absolute mount actions with finger_m")
    rows = group["source_bindings"]
    sources = {b["source_hdf5_sha256"]: b for b in rows}
    ids = {r["source_id"] for r in rows}
    if (
        len(ids) != len(rows)
        or len(sources) != len(rows)
        or set(sources) != set(receipts)
        or set(sources) != set(training["training_sources"])
    ):
        raise ValueError("approved training sources and ACT source digests differ")
    counters = {sha: Counter() for sha in sources}
    for (sha, start, stop), (row, paths) in clips.items():
        binding = sources[sha]
        expected = {
            "source_id": row["source_id"],
            "station_offset": row["station_offset"],
            "recovery": row["recovery_frames"] > 0,
        }
        trace = dataset / "provenance/replays" / sha / "replay_120hz.npz"
        if (
            expected != training["training_sources"][sha]
            or row["source_id"] != binding["source_id"]
            or receipts[sha]["replay"]["exported_action_sha256"]
            != binding["exported_action_sha256"]
            or file_digest(trace) != binding["trace_sha256"]
        ):
            raise ValueError(
                "source identity or packaged independent replay differs from approval"
            )
        actions = np.asarray(
            pq.read_table(paths["parquet"], columns=["action"])["action"].to_pylist()
        )
        if actions.shape != (stop - start, 7) or not np.isfinite(actions).all():
            raise ValueError("invalid supervised 7D action column")
        with h5py.File(binding["path"], "r") as recording:
            ep = recording["episode"]
            if (
                ep.attrs["source_id"] != row["source_id"]
                or ep.attrs["split"] != "training"
                or not ep["expert_label_valid"][start:stop].all()
                or not np.array_equal(actions[:, 6], ep["expert_recovery_action"][start:stop, 7])
            ):
                raise ValueError(
                    "Parquet gripper supervision differs from the approved training HDF5"
                )
        values, freq = np.unique(actions[:, 6], return_counts=True)
        counters[sha].update(dict(zip(values.tolist(), freq.tolist(), strict=True)))
    total = sum(counters.values(), Counter())
    levels = endpoints(sorted(total)).tolist()
    counts = [total[x] for x in levels]
    if sum(counts) != read(dataset / "meta/info.json")["total_frames"]:
        raise ValueError("supervised frame count differs from the dataset total")
    source_counts = {
        sha: {
            "source_id": b["source_id"],
            "counts": [counters[sha][x] for x in levels],
            "wire_sha256": b["exported_action_sha256"],
            "trace_sha256": b["trace_sha256"],
        }
        for sha, b in sources.items()
    }
    return {
        "commands_m": levels,
        "counts": counts,
        "supervised_frames": sum(counts),
        "sources": source_counts,
    }


def build(baseline, acquisition, group, output):
    checkpoint, dataset = baseline / "checkpoint", baseline / "dataset"
    if output.exists() or any(
        output.resolve().is_relative_to(p.resolve()) for p in (baseline, acquisition)
    ):
        raise ValueError(
            "decoder output must be a fresh path outside the baseline and acquisition"
        )
    check_files(checkpoint, BASE_FILES)
    training = read(checkpoint / "training.json")
    identity = read(baseline / "identity.json")
    parent_id = directory_digest(checkpoint)
    dataset_id = fingerprint(dataset)
    if (
        training["backend"] != "lerobot_act"
        or identity["checkpoint"] != parent_id
        or training != identity["training"]
        or file_digest(checkpoint / "act.safetensors") != training["weights_sha256"]
        or dataset_id != training["training_dataset_fingerprint"]
    ):
        raise ValueError("baseline identity, weights or training dataset fingerprint differs")
    roster = acquisition / "train-lists.json"
    stations = acquisition / "stations.json"
    frozen = read(acquisition / "manifest.json")["sha256"]
    if any(file_digest(p) != frozen[p.name] for p in (roster, stations)):
        raise ValueError("frozen training roster or station manifest changed")
    metadata = {
        "algorithm": ALGORITHM,
        "midpoint_tie": "smaller",
        "group": group,
        "parent_checkpoint": parent_id,
        "training_json_sha256": file_digest(checkpoint / "training.json"),
        "weights_sha256": training["weights_sha256"],
        "dataset_fingerprint": dataset_id,
        "train_lists_sha256": frozen[roster.name],
        "stations_sha256": frozen[stations.name],
    }
    metadata.update(label_counts(dataset, training, stations, read(roster)[group]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "checkpoint"
        staged.mkdir()
        for name in BASE_FILES:
            copyfile(checkpoint / name, staged / name)
        if directory_digest(staged) != parent_id:
            raise ValueError("parent ACT checkpoint changed during packaging")
        (staged / MANIFEST).write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        validate(staged)
        candidate = directory_digest(staged)
        staged.rename(output)
    return {
        "group": group,
        "checkpoint": candidate,
        "parent_checkpoint": parent_id,
        "weights_sha256": training["weights_sha256"],
        "dataset_fingerprint": dataset_id,
        "commands_m": metadata["commands_m"],
        "counts": metadata["counts"],
        "sources": len(metadata["sources"]),
        "supervised_frames": metadata["supervised_frames"],
    }


def main():
    p = argparse.ArgumentParser(__doc__)
    for key in ("baseline", "acquisition", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--group", choices=("narrow", "continuous", "all"), required=True)
    args = p.parse_args()
    print(json.dumps(build(args.baseline, args.acquisition, args.group, args.output), indent=2))


if __name__ == "__main__":
    main()
