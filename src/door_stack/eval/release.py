"""Verify the same audited training package and paired fixed-arm canary before Slurm."""

import argparse
import hashlib
import json
from pathlib import Path
from math import hypot, sqrt
from door_stack.contracts.outcome import validate_physics
from door_stack.data.fingerprint import fingerprint
from door_stack.eval.stage_metrics import first_task_failure


def wilson(success, total):
    z = 1.959963984540054
    p = success / total
    denom = 1 + z * z / total
    mid = (p + z * z / (2 * total)) / denom
    radius = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return [max(0.0, mid - radius), min(1.0, mid + radius)]


def validate_rollout(row, embodiment="fixed"):
    if row["embodiment"] != embodiment:
        raise ValueError(f"{embodiment} evaluation requires matching rollout embodiment")
    if not row["video"]:
        raise ValueError("missing policy rollout video")
    validate_physics(row, 30)
    physical = row["physical"]
    for key in ("knob_grasp_frame", "unlock_frame", "gap_frame"):
        frame = physical[key]
        if frame is not None and (type(frame) is not int or not 0 <= frame < row["frames"]):
            raise ValueError(f"{key} falls outside the recorded rollout")
    samples = physical["knob_hold_120hz"]
    ticks = samples["samples"]
    gap, loss = samples["first_gap_tick"], samples["first_loss_tick"]
    if (
        type(ticks) is not int or ticks != row["frames"] * 4
        or (gap is None) != (physical["knob_hold_start_frame"] is None)
        or (gap is not None and (type(gap) is not int or not 1 <= gap <= ticks
                                or (gap - 1) // 4 != physical["knob_hold_start_frame"]))
        or (loss is None) != (physical["knob_hold_first_loss_frame"] is None)
        or (loss is not None and (type(loss) is not int or gap is None or not gap <= loss <= ticks
                                 or (loss - 1) // 4 != physical["knob_hold_first_loss_frame"]))
        or (row["strict"] and loss is not None)
    ):
        raise ValueError("policy outcome disagrees with 120 Hz bilateral grip evidence")


def score(rows, stations, split, checkpoint, *, embodiment="fixed"):
    sites = {s["source"]: s["offset"] for s in stations["stations"][split]}
    expected = {
        (site, seed) for site in sites for seed in stations["config"]["evaluation_replicates"]
    }
    observed = set()
    per_site = {s: [0, 0] for s in sites}
    reasons = {}
    stages = dict(
        grasp=0,
        unlock=0,
        gap=0,
        open_above_29=0,
        any_overspeed=0,
        first_close_succeeded=0,
        missed_off_target=0,
        recovered_after_off_target_close=0,
    )
    for r in rows:
        key = (r["station_id"], r["reset_seed"])
        if key in observed or key not in expected or r["station_offset"] != sites[key[0]]:
            raise ValueError(f"wrong/duplicate preregistered evaluation reset {key}")
        observed.add(key)
        if r["split"] != split or r["checkpoint"] != checkpoint or r["condition"] != "B":
            raise ValueError("mismatched run, control contract or checkpoint")
        validate_rollout(r, embodiment)
        for name, field in (
            ("grasp", "knob_grasp_frame"),
            ("unlock", "unlock_frame"),
            ("gap", "gap_frame"),
        ):
            stages[name] += r["physical"][field] is not None
        stages["any_overspeed"] += r["seconds_above_limit"] > 0
        stages["open_above_29"] += r["physical"]["final_door_angle_deg"] > 29.0
        for metric in (
            "first_close_succeeded",
            "missed_off_target",
            "recovered_after_off_target_close",
        ):
            stages[metric] += r["grasp_attempts"][metric]
        bucket = per_site[key[0]]
        bucket[0] += r["strict"]
        bucket[1] += 1
        if not r["strict"]:
            reason = first_task_failure(r["physical"], r["first_failure"])["phase"]
            reasons[reason] = reasons.get(reason, 0) + 1
    if observed != expected:
        raise ValueError(f"incomplete {split} matrix {len(observed)}/{len(expected)}")
    passed = sum(k for k, n in per_site.values())
    return dict(
        success=passed,
        attempts=len(rows),
        fraction=passed / len(rows),
        stations=per_site,
        failures=reasons,
        stages=stages,
        station_wilson95={k: wilson(a, n) for k, (a, n) in per_site.items()},
    )


def check(dataset, stations_path, report_path, *, verify_parent_physics=False):
    from door_stack.data.expansion import inspect

    s = json.loads(stations_path.read_text())
    c = json.loads(report_path.read_text())
    if c["stations_sha256"] != hashlib.sha256(stations_path.read_bytes()).hexdigest():
        raise ValueError("canary used a different frozen station manifest")
    audit = json.loads((dataset / "meta/audit.json").read_text())
    info = json.loads((dataset / "meta/info.json").read_text())
    if (
        audit["split"] != "training"
        or audit["accepted"] < 200
        or audit["clips"] != info["total_episodes"]
        or audit["clips"] != len(audit["episodes"])
    ):
        raise ValueError("insufficient full, audited continuous-coverage training set")
    allowed = {r["source"]: r["offset"] for r in s["stations"]["training"]}
    for e in audit["episodes"]:
        if (
            allowed[e["source_id"]] != e["station_offset"]
            or e["split"] != "training"
            or any(k not in allowed for k in e["parent_source_ids"])
        ):
            raise ValueError("unregistered geometry or source leakage in training export")
    inspect(dataset, s, c["stations_sha256"], verify_parent_physics=verify_parent_physics)
    dataset_digest = fingerprint(dataset)
    if c["all"]["training"]["training_dataset_fingerprint"] != dataset_digest:
        raise ValueError("full-data canary did not train on this dataset")
    matched = [c[key]["training"] for key in ("narrow", "continuous")]
    if matched[0]["training_dataset_fingerprint"] == matched[1]["training_dataset_fingerprint"]:
        raise ValueError("coverage controls used identical training packages")
    for key in (
        "backend",
        "action_representation",
        "seed",
        "steps",
        "batch_size",
        "learning_rate",
        "fps",
        "horizon",
        "frames",
        "sources",
    ):
        if matched[0][key] != matched[1][key]:
            raise ValueError(f"unmatched canary comparison: {key}")
    full = {
        e["source_sha256"]: dict(
            source_id=e["source_id"],
            station_offset=e["station_offset"],
            recovery=e["recovery_frames"] > 0,
        )
        for e in audit["episodes"]
    }
    if len(full) != audit["accepted"] or c["all"]["training"]["training_sources"] != full:
        raise ValueError("full-data source identities differ from audited rollouts")
    recoveries = []
    for name, meta in zip(("narrow", "continuous"), matched, strict=True):
        sources = meta["training_sources"]
        if len(sources) != meta["sources"]:
            raise ValueError("coverage comparison contains repeated sources")
        for source_digest, site in sources.items():
            if source_digest not in full or full[source_digest] != site:
                raise ValueError("comparison uses a source outside the full training cohort")
            in_narrow = (
                hypot(*site["station_offset"][:2]) <= s["config"]["narrow_training_radius_m"]
            )
            if in_narrow != (name == "narrow"):
                raise ValueError("observed coverage differs from registered treatment")
        recoveries.append(sum(site["recovery"] for site in sources.values()))
    if recoveries[0] != recoveries[1] or not 0 < recoveries[0] < matched[0]["sources"]:
        raise ValueError("recovery and normal sources were not matched")
    scores = {}
    for key in ("narrow", "continuous", "all"):
        v = c[key]
        scores[key] = {
            split: score(v[split], s, split, v["checkpoint"])
            for split in ("development", "sealed")
        }
    limit = s["config"]["strict_success_fraction"]
    if not all(scores["all"][split]["fraction"] >= limit for split in ("development", "sealed")):
        raise ValueError(
            "continuous full-data ACT did not clear the development and sealed strict gates"
        )
    return dict(
        dataset_sha256=dataset_digest,
        stations_sha256=c["stations_sha256"],
        scores=scores,
        gate_fraction=limit,
    )


def main():
    p = argparse.ArgumentParser(__doc__)
    for key in ("dataset", "stations", "canary-report"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument(
        "--verify-parent-physics",
        action="store_true",
        help="re-audit local parent HDF5 tensors and independent replay traces",
    )
    a = p.parse_args()
    print(
        json.dumps(
            check(
                a.dataset,
                a.stations,
                a.canary_report,
                verify_parent_physics=a.verify_parent_physics,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
