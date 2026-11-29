"""Run the released fixed-arm ACT on the paired floating development resets."""

import argparse
from pathlib import Path

import numpy as np

from door_stack.data.auditor import file_digest
from door_stack.data.fingerprint import directory_digest
from door_stack.eval.release import check, score
from door_stack.eval.runner import read_trial
from training.lerobot_dp_act.experiment import ROOT, load, run_matrix, write


def verify_trace(path, prefix, count):
    with np.load(path, allow_pickle=False) as trace:
        ticks = trace[prefix + "tick"]
        if ticks.shape != (count,) or not np.array_equal(np.diff(ticks), np.ones(count - 1)):
            raise ValueError(f"missing 120 Hz physics tick in {path}")
        for field, shape in (
            ("root_state", (13,)),
            ("world_mount", (4, 4)),
            ("world_eef", (4, 4)),
            ("foot_ground_force", (4, 3)),
        ):
            values = trace[prefix + field]
            if values.shape != (count, *shape) or not np.isfinite(values).all():
                raise ValueError(f"invalid measured {field} in {path}")


def support_evidence(row, path):
    support = row["floating_support"]
    standing, execution = support["standing"], support["execution"]
    expected = 4 * row["frames"]
    if (
        file_digest(path / "standing.npz") != support["standing_trace_sha256"]
        or load(path / "standing.json") != standing
        or not standing["accepted"]
        or standing["samples"] != 240
        or standing["sample_hz"] != 120
        or execution["sample_hz"] != 120
        or execution["samples"] != expected
        or bool(execution["failures"]) == execution["accepted"]
        or (support["first_support_failure"] is None) != execution["accepted"]
        or (row["strict"] and not execution["accepted"])
    ):
        raise ValueError(f"inconsistent floating standing or execution evidence in {path}")
    verify_trace(path / "standing.npz", "", 240)
    verify_trace(path / "physical.npz", "b2_", expected)
    return support


def fixed_evidence(canary, stations):
    source = ROOT / "experiment-source.json"
    if source.read_bytes() != (canary / "inputs/experiment-source.json").read_bytes():
        raise ValueError("experiment checkout differs from the fixed-arm source receipt")
    release = load(canary / "release.json")
    if release != check(
        canary / "all/dataset", stations, canary / "canary.json", verify_parent_physics=True
    ):
        raise ValueError("fixed-arm release receipt differs from independently checked canary")
    data = load(canary / "canary.json")["all"]
    checkpoint = canary / "all/checkpoint"
    digest = directory_digest(checkpoint)
    if digest != data["checkpoint"]:
        raise ValueError("fixed-arm policy checkpoint differs from the released model")
    rows = data["development"]
    for row in rows:
        path = canary / "all/development" / row["station_id"] / str(row["reset_seed"])
        if read_trial(path) != row:
            raise ValueError(f"fixed trial differs from released canary in {path}")
    return rows, checkpoint, digest


def pair(fixed, floating, canary, dest):
    reference = {(r["station_id"], r["reset_seed"]): r for r in fixed}
    outcomes = {"both": 0, "fixed_only": 0, "floating_only": 0, "neither": 0}
    pairs = []
    for r in floating:
        key = r["station_id"], r["reset_seed"]
        f = reference.pop(key)
        if any(f[k] != r[k] for k in ("station_offset", "checkpoint", "condition", "split")):
            raise ValueError(f"fixed and floating policy trial bindings differ for {key}")
        path = dest / "development" / key[0] / str(key[1])
        s = support_evidence(r, path)
        fixed_path = canary / "all/development" / key[0] / str(key[1])
        result = (("neither", "floating_only"), ("fixed_only", "both"))[f["strict"]][r["strict"]]
        outcomes[result] += 1
        pairs.append(
            {
                "station": key[0],
                "reset_seed": key[1],
                "station_offset": r["station_offset"],
                "fixed_result": str(fixed_path / "result.json"),
                "fixed_video": str(fixed_path / "rollout.mp4"),
                "floating_result": str(path / "result.json"),
                "floating_video": str(path / "rollout.mp4"),
                "floating_120hz": str(path / "physical.npz"),
                "standing_120hz": str(path / "standing.npz"),
                "fixed_strict": f["strict"],
                "floating_strict": r["strict"],
                "fixed_first_failure": f["first_failure"],
                "floating_first_failure": r["first_failure"],
                "first_support_failure": s["first_support_failure"],
                "mount_translation_error_m": s["standing"]["mount_translation_error_m"],
                "mount_rotation_error_rotvec_rad": s["standing"][
                    "mount_rotation_error_rotvec_rad"
                ],
                "support_metrics": s["execution"]["metrics"],
            }
        )
    if reference:
        raise ValueError(f"missing floating pairs: {list(reference)}")
    return outcomes, pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("canary", "stations", "output"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--act-python", type=lambda s: Path(s).absolute(), required=True)
    args = p.parse_args()
    fixed, checkpoint, digest = fixed_evidence(args.canary, args.stations)
    registration = load(args.stations)
    fixed_score = score(fixed, registration, "development", digest)
    floating = run_matrix(
        args.act_python,
        "act",
        checkpoint,
        digest,
        args.output,
        args.stations,
        "development",
        "b2arx",
    )
    floating_score = score(floating, registration, "development", digest, embodiment="b2arx")
    counts, pairs = pair(fixed, floating, args.canary, args.output)
    write(
        args.output / "paired.json",
        {
            "checkpoint": digest,
            "stations_sha256": file_digest(args.stations),
            "fixed_release_sha256": file_digest(args.canary / "release.json"),
            "experiment_source_sha256": file_digest(ROOT / "experiment-source.json"),
            "split": "development",
            "condition": "B",
            "policy_hz": 30,
            "physics_hz": 120,
            "fixed": fixed_score,
            "floating": floating_score,
            "paired_counts": counts,
            "pairs": pairs,
        },
    )


if __name__ == "__main__":
    main()
