"""Evidence at the fixed/floating and Slurm checkpoint boundaries."""

import json

import numpy as np
import pytest

from door_stack.data.auditor import file_digest
from door_stack.data.fingerprint import directory_digest
from training.groot_n17.evaluate_local import trained_checkpoint
from training.lerobot_dp_act.floating_pairs import pair, support_evidence, verify_trace


def put(path, data):
    path.write_text(json.dumps(data))


def test_floating_rejects_missing_physics_tick_and_nonfinite_mount(tmp_path):
    path = tmp_path / "physical.npz"
    arrays = {"tick": np.array([1, 2, 3, 5])}
    for key, dims in (
        ("world_mount", (4, 4)),
        ("world_eef", (4, 4)),
        ("root_state", (13,)),
        ("foot_ground_force", (4, 3)),
    ):
        arrays[key] = np.zeros((4, *dims))
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="missing 120 Hz"):
        verify_trace(path, "", 4)
    arrays["tick"][-1] = 4
    arrays["world_mount"][1, 0, 3] = np.nan
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="world_mount"):
        verify_trace(path, "", 4)


def test_floating_rejects_changed_checkpoint_or_stale_support_receipt(tmp_path):
    row = {
        "station_id": "site",
        "station_offset": [0, 0, 0],
        "reset_seed": 10,
        "condition": "B",
        "split": "development",
        "checkpoint": "training",
        "frames": 1,
        "strict": True,
    }
    with pytest.raises(ValueError, match="trial bindings"):
        pair([row], [dict(row, checkpoint="different")], tmp_path, tmp_path)
    (tmp_path / "standing.npz").write_bytes(b"changed")
    row["floating_support"] = {"standing": {}, "execution": {}, "standing_trace_sha256": "old"}
    with pytest.raises(ValueError, match="floating standing"):
        support_evidence(row, tmp_path)


def test_requires_successful_slurm_export_bound_to_actual_weights_and_job(tmp_path):
    src = tmp_path / "inference"
    src.mkdir()
    from training.groot_n17 import GRIPPER_HEAD, GRIPPER_WEIGHTS

    audit = dict(mode="lora", gripper_head=GRIPPER_HEAD,
                 processor_state_dropout=0.2, encoded_state_dropout=0.0)
    put(src / "door_training.json", audit)
    put(src / "processor_config.json", {"processor_kwargs": {"modality_configs": {
        "new_embodiment": {"video": {"delta_indices": [-1, 0]}}}}})
    (src / GRIPPER_WEIGHTS).write_bytes(b"classifier")
    stations = tmp_path / "stations.json"
    put(stations, {"test": "station manifest"})
    manifest = tmp_path / "MANIFEST.sha256"
    manifest.write_text("test submission manifest")
    settings = {"steps": 10000, "history": 2, "dropout": 0.2}
    put(tmp_path / "training_args.json", settings)
    submit = tmp_path / "submission.json"
    put(submit, {"slurm_job": "1234;cluster"})
    trained = tmp_path / "training-receipt.json"
    receipt = {
        "job_id": "1234",
        "mode": "lora",
        "training_args": settings,
        "manifest_sha256": file_digest(manifest),
        "stations_sha256": file_digest(stations),
        "relative_checkpoint": "runs/1234_lora/inference",
        "checkpoint_sha256": directory_digest(src),
    }
    put(trained, receipt)
    assert trained_checkpoint(submit, trained, src, stations) == receipt
    put(src / "door_training.json", dict(audit, corrupt=True))
    with pytest.raises(ValueError, match="Slurm"):
        trained_checkpoint(submit, trained, src, stations)
    put(src / "door_training.json", audit)
    put(submit, {"slurm_job": "9999"})
    with pytest.raises(ValueError, match="Slurm"):
        trained_checkpoint(submit, trained, src, stations)


def test_act_cli_preserves_virtual_environment_python(tmp_path, monkeypatch):
    import sys

    from training.lerobot_dp_act import experiment

    python = tmp_path / "bin/python"
    python.parent.mkdir()
    python.symlink_to(sys.executable)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "experiment",
            "--act-python",
            str(python),
            "--stations",
            "stations.json",
            "--train-lists",
            "sources.json",
            "--output",
            str(tmp_path / "run"),
        ],
    )

    class Complete(Exception):
        pass

    def inspect(args):
        assert args.act_python == python and args.act_python.is_symlink()
        raise Complete

    monkeypatch.setattr(experiment, "train", inspect)
    with pytest.raises(Complete):
        experiment.main()
