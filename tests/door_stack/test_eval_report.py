"""Test reporting against completed, synthetic training-split matrices without launching Kit."""

import re
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

import numpy as np
import pytest

from door_stack.contracts.outcome import STRICT_THRESHOLDS
from door_stack.eval.release import validate_rollout
from door_stack.eval.runner import rollout_hashes
from door_stack.eval.stage_metrics import first_task_failure
from training.lerobot_dp_act import experiment


@pytest.mark.parametrize("grasp,unlock,gap,frame,reason", [
    (210, 1149, 557, 557, "gap_without_prior_unlock"),
    (210, None, 557, 557, "gap_without_prior_unlock"),
    (210, 557, 557, 557, "gap_without_prior_unlock"),
    (210, 210, 557, 210, "unlock_without_prior_grasp"),
    (None, 1149, 557, 557, "gap_without_prior_unlock"),
    (210, 340, 532, 1287, "arm_speed"),
    (None, None, None, 1287, "arm_speed"),
])
def test_first_failed_requirement_and_actual_stop(grasp, unlock, gap, frame, reason):
    physical = dict(knob_grasp_frame=grasp, unlock_frame=unlock, gap_frame=gap)
    stop = dict(frame=1287, reason="arm_speed", phase="hold")
    failure = first_task_failure(physical, stop)
    assert (failure["frame"], failure["reason"]) == (frame, reason)
    assert stop == dict(frame=1287, reason="arm_speed", phase="hold")


def test_report_counts_event_failure_separately_from_stop(report_args):
    directory = report_args.output / "all/training"
    matrix = experiment.load(directory / "matrix.json")
    row = matrix[0]
    row["physical"]["unlock_frame"] = 0
    row["first_failure"]["phase"] = "hold"
    trial = directory / row["station_id"] / str(row["reset_seed"])
    experiment.write(trial / "result.json", row)
    experiment.write(directory / "matrix.json", matrix)
    scores = experiment.evaluate(report_args, "training")
    assert scores["all"]["failures"] == {"grasp": 4}
    records = experiment.load(report_args.output / "training-videos.json")["trials"]
    recorded = next(r for r in records if r["group"] == "all" and r["station_id"] == row["station_id"]
                    and r["reset_seed"] == row["reset_seed"])
    assert recorded["first_failure"] == dict(frame=0, phase="grasp", reason="unlock_without_prior_grasp")
    assert recorded["stop_event"] == row["first_failure"]


@pytest.mark.parametrize("invalid", [-1, 1, 0.5, float("nan"), False])
def test_rejected_physics_must_have_valid_event_frames(report_args, invalid):
    row = experiment.load(report_args.output / "all/training/matrix.json")[0]
    row["physical"]["unlock_frame"] = invalid
    with pytest.raises(ValueError, match="unlock_frame"):
        validate_rollout(row)


@pytest.fixture
def report_args(tmp_path):
    sites = [{"source": f"test site {n}", "offset": [n, 0, 0]} for n in (0, 1)]
    seeds = [13, 42]
    args = SimpleNamespace(output=tmp_path, stations=tmp_path / "frozen.json", act_python=None)
    experiment.write(
        args.stations,
        {"stations": {"training": sites}, "config": {"evaluation_replicates": seeds}},
    )
    for group in experiment.CONDITIONS:
        directory = tmp_path / group
        checkpoint = directory / "checkpoint"
        checkpoint.mkdir(parents=True)
        (checkpoint / "weights").write_bytes(group.encode())
        digest = experiment.directory_digest(checkpoint)
        experiment.write(directory / "identity.json", {"checkpoint": digest})
        rows = []
        for site in sites:
            for seed in seeds:
                trial = directory / "training" / site["source"] / str(seed)
                trial.mkdir(parents=True)
                (trial / "rollout.mp4").write_bytes(b"fixture for path and checksum tests")
                np.savez(
                    trial / "physical.npz",
                    safety_120hz=[[i, 0, 0, 0] for i in (1, 2, 3, 4)],
                    safety_columns=["tick", "hinge_rad", "left_knob_n", "right_knob_n"],
                )
                row = {
                    "split": "training",
                    "station_id": site["source"],
                    "station_offset": site["offset"],
                    "reset_seed": seed,
                    "condition": "B",
                    "embodiment": "fixed",
                    "checkpoint": digest,
                    "frames": 1,
                    "peak_arm_rad_s": 0,
                    "seconds_above_limit": 0,
                    "hold_s": 0,
                    "strict": False,
                    "first_failure": {"phase": "grasp", "reason": "timeout", "frame": 0},
                    "physical": {
                        "frames": 1,
                        "finite_evidence": True,
                        "thresholds": STRICT_THRESHOLDS,
                        "sample_alignment": "post_action_physics",
                        "knob_grasp_frame": None,
                        "unlock_frame": None,
                        "gap_frame": None,
                        "final_door_angle_deg": 0,
                        "knob_hold_start_frame": None,
                        "knob_hold_first_loss_frame": None,
                        "knob_hold_120hz": {
                            "samples": 4,
                            "first_gap_tick": None,
                            "first_loss_tick": None,
                        },
                    },
                    "grasp_attempts": {
                        "first_close_succeeded": False,
                        "missed_off_target": False,
                        "recovered_after_off_target_close": False,
                    },
                    "video": f"/outputs/training/{site['source']}/{seed}/rollout.mp4",
                    "evidence_sha256": rollout_hashes(trial),
                }
                experiment.write(trial / "result.json", row)
                rows.append(row)
        experiment.write(directory / "training/matrix.json", rows)
    return args


def test_reports_cover_each_verified_trial_with_openable_host_paths(report_args):
    root = report_args.output
    scores = experiment.evaluate(report_args, "training")
    records = experiment.load(root / "training-videos.json")["trials"]
    report = (root / "training-report.md").read_text()
    assert scores == experiment.load(root / "training-scores.json")
    assert len(records) == 12 == sum(group["attempts"] for group in scores.values())
    assert report.count("0/2（") == report.count("抓握 2") == 6
    assert "95% Wilson" in report
    assert "/outputs" not in report
    links = [unquote(target) for target in re.findall(r"\]\(([^)]+\.mp4)\)", report)]
    assert len(links) == len(records) and set(links) == {row["video"] for row in records}
    for row in records:
        trial = root / row["group"] / "training" / row["station_id"] / str(row["reset_seed"])
        assert not Path(row["video"]).is_absolute()
        assert root / row["video"] == trial / "rollout.mp4"
        assert root / row["physical_trace"] == trial / "physical.npz"
        assert row["evidence_sha256"] == rollout_hashes(trial)
        assert row["first_failure"] == experiment.load(root / row["receipt"])["first_failure"]


def test_damaged_last_group_prevents_report_and_score_publication(report_args):
    root = report_args.output
    (root / "all/training/test site 1/42/rollout.mp4").write_bytes(b"damaged fixture")
    with pytest.raises(ValueError, match="rollout evidence"):
        experiment.evaluate(report_args, "training")
    assert not list(root.glob("training-*"))


def test_unwritable_report_prevents_score_publication(report_args):
    root = report_args.output
    (root / "training-report.md").mkdir()
    with pytest.raises(IsADirectoryError):
        experiment.evaluate(report_args, "training")
    assert not (root / "training-scores.json").exists()
