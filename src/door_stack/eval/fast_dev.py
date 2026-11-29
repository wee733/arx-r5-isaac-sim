"""Run five frozen development resets through 07 and report measured task stages."""

import argparse
import json
from pathlib import Path

import numpy as np

from door_stack.data.auditor import file_digest
from door_stack.data.fingerprint import directory_digest
from door_stack.eval.release import score
from door_stack.eval.stage_metrics import first_task_failure


PROTOCOL = Path(__file__).resolve().parents[3] / "configs/sim/fast_dev5.json"


def load(path):
    return json.loads(path.read_text())


def validate_probe(probe, workspace):
    source = load(workspace)
    if probe["protocol"] != "fast_dev5" or file_digest(workspace) != probe["workspace_sha256"]:
        raise ValueError("fast_dev5 belongs to a different frozen workspace")
    sites = source["stations"]["development"]
    boxes = source["config"]["bounds"]
    box = np.asarray(boxes["development"])
    for other in ("training", "sealed"):
        forbidden = np.asarray(boxes[other])
        if not ((box[:, 1] < forbidden[:, 0]) | (forbidden[:, 1] < box[:, 0])).any():
            raise ValueError(f"development region intersects {other}")
    normalized = (np.asarray([s["offset"] for s in sites]) - box[:, 0]) / (box[:, 1] - box[:, 0])
    if not np.isfinite(normalized).all() or not ((normalized >= 0) & (normalized <= 1)).all():
        raise ValueError("station outside the registered development bounds")
    chosen = [int(np.argmin(np.linalg.norm(normalized - 0.5, axis=1)))]
    while len(chosen) < 5:
        distance = np.linalg.norm(normalized[:, None] - normalized[chosen], axis=2).min(axis=1)
        if distance.max() <= 0:
            raise ValueError("fast_dev5 requires five distinct geometries")
        chosen.append(int(np.argmax(distance)))
    if (probe["stations"] != {"development": [sites[i] for i in chosen]}
            or probe["config"]["evaluation_replicates"] != [source["config"]["evaluation_replicates"][0]]):
        raise ValueError("fast_dev5 station selection or seed differs from registration")


def summary(probe, rows, checkpoint):
    totals = score(rows, probe, "development", checkpoint)
    stations = []
    for row in rows:
        p = row["physical"]
        stations.append(dict(
            station=row["station_id"], seed=row["reset_seed"], attempts=1,
            grasp=int(p["knob_grasp_frame"] is not None), unlock=int(p["unlock_frame"] is not None),
            strict=int(row["strict"]), stop=row["first_failure"],
            first_failure=first_task_failure(p, row["first_failure"]),
            directory=f"development/{row['station_id']}/{row['reset_seed']}",
        ))
    return dict(protocol="fast_dev5", checkpoint=checkpoint, attempts=totals["attempts"],
                grasp=totals["stages"]["grasp"], unlock=totals["stages"]["unlock"],
                strict=totals["success"], by_station=stations)


def measured_report(workspace, directory, checkpoint):
    from door_stack.eval.runner import read_trial

    probe = load(directory / "stations.json")
    if probe != load(PROTOCOL):
        raise ValueError("measured protocol differs from the preregistered fast_dev5 definition")
    validate_probe(probe, workspace)
    rows = load(directory / "development/matrix.json")
    report = summary(probe, rows, checkpoint)
    for trial, row in zip(report["by_station"], rows, strict=True):
        if read_trial(directory / trial["directory"]) != row:
            raise ValueError(f"fast_dev5 matrix differs from recorded physics for {trial['station']}")
    return report


def main():
    from training.lerobot_dp_act.experiment import run_matrix, write

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", required=True)
    p.add_argument("--policy-python", required=True, type=lambda s: Path(s).absolute())
    for name in ("checkpoint", "workspace", "output"):
        p.add_argument("--" + name, required=True, type=lambda s: Path(s).resolve())
    args = p.parse_args()
    probe = load(PROTOCOL)
    validate_probe(probe, args.workspace)
    checkpoint = directory_digest(args.checkpoint)
    rows = run_matrix(args.policy_python, args.backend, args.checkpoint, checkpoint, args.output,
                      PROTOCOL, "development", "fixed")
    report = summary(probe, rows, checkpoint)
    write(args.output / "fast_dev5.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
