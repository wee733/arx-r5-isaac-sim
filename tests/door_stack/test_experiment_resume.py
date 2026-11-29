"""Resume uses the actual source, training request and published weight identity."""

import argparse
import json
from pathlib import Path

import pytest
import numpy as np

from door_stack.data.auditor import file_digest
from door_stack.data.fingerprint import fingerprint
from door_stack.eval import runner
from training.lerobot_dp_act import experiment


def write(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def experiment_args(tmp_path):
    source = tmp_path / "source.h5"
    source.write_bytes(b"initial source")
    source_hash = file_digest(source)
    wire = tmp_path / "wire_actions.npy"
    wire.write_bytes(b"exported actions")
    trace = tmp_path / "replay_120hz.npz"
    trace.write_bytes(b"sampled replay")
    binding = dict(path=str(source), source_id="train_0", source_hdf5_sha256=source_hash,
                   exported_action_sha256=file_digest(wire), trace_sha256=file_digest(trace))
    sites = tmp_path / "stations.json"
    write(sites, {})
    output = tmp_path / "experiment"
    plan = {"frame_budget": 3}
    for name in experiment.CONDITIONS:
        dataset = output / name / "dataset"
        checkpoint = output / name / "checkpoint"
        checkpoint.mkdir(parents=True)
        meta = dataset / "meta"
        meta.mkdir(parents=True)
        write(meta / "info.json", {"total_frames": 5})
        write(
            meta / "audit.json",
            dict(
                split="training",
                episodes=[
                    dict(
                        source_sha256=source_hash,
                        source_id="train_0",
                        station_offset=[0, 0, 0],
                        recovery_frames=1,
                    )
                ],
            ),
        )
        archived = dataset / "provenance/replays" / source_hash
        archived.mkdir(parents=True)
        (archived / "replay_120hz.npz").write_bytes(trace.read_bytes())
        replay = dict(source_hdf5_sha256=source_hash, exported_action_sha256=file_digest(wire))
        write(meta / "source_receipts.json", dict(stations_sha256=file_digest(sites),
                                                 sources={source_hash: {"replay": replay}}))
        (checkpoint / "act.safetensors").write_bytes(b"trained weights")
        write(
            checkpoint / "training.json",
            dict(
                seed=41,
                batch_size=2,
                steps=11,
                frames=5 if name == "all" else 3,
                training_sources={
                    source_hash: dict(source_id="train_0", station_offset=[0, 0, 0], recovery=True)
                },
                training_dataset_fingerprint=fingerprint(dataset),
                weights_sha256=file_digest(checkpoint / "act.safetensors"),
            ),
        )
        plan[name] = {"sources": [str(source)], "source_bindings": [binding], "recovery_episodes": 1}
    path = tmp_path / "sources.json"
    write(path, plan)
    return argparse.Namespace(
        train_lists=path,
        parent_source=[],
        stations=sites,
        output=output,
        seed=41,
        steps=11,
        batch_size=2,
        act_python=Path("python"),
    )


@pytest.mark.parametrize(
    "changed",
    [
        "seed",
        "steps",
        "batch_size",
        "frame_budget",
        "source",
        "parent_source",
        "dataset",
        "weights",
        "published_identity",
    ],
)
def test_rejects_stale_experiment(experiment_args, changed):
    args = experiment_args
    experiment.train(args)
    experiment.train(args)
    target = args.output / "narrow"
    if changed in {"seed", "steps", "batch_size"}:
        setattr(args, changed, 99)
    elif changed == "frame_budget":
        plan = experiment.load(args.train_lists)
        plan[changed] += 1
        write(args.train_lists, plan)
    elif changed == "source":
        Path(experiment.load(args.train_lists)["narrow"]["sources"][0]).write_bytes(b"other")
    elif changed == "parent_source":
        args.parent_source = [Path(experiment.load(args.train_lists)["narrow"]["sources"][0])]
    elif changed == "dataset":
        (target / "dataset" / "changed.parquet").write_bytes(b"damaged export")
    elif changed == "weights":
        (target / "checkpoint" / "act.safetensors").write_bytes(b"replaced weights")
    else:
        (target / "checkpoint" / "different.json").write_text("{}")
    with pytest.raises(ValueError, match="differs"):
        experiment.train(args)


@pytest.mark.parametrize("damaged", ["path", "source_hdf5_sha256", "exported_action_sha256", "trace_sha256"])
def test_invalid_final_group_stops_before_any_export_or_resume(experiment_args, damaged):
    args = experiment_args
    args.output = args.output.parent / "fresh"
    plan = experiment.load(args.train_lists)
    plan["all"]["source_bindings"][0][damaged] = "different"
    write(args.train_lists, plan)
    with pytest.raises(ValueError, match="differs"):
        experiment.train(args)
    assert not args.output.exists()


@pytest.mark.parametrize("file", ["wire_actions.npy", "replay_120hz.npz"])
def test_replaced_source_evidence_stops_resume_before_identity(experiment_args, file):
    args = experiment_args
    source = Path(experiment.load(args.train_lists)["all"]["sources"][0])
    (source.parent / file).write_bytes(b"changed bytes")
    with pytest.raises(ValueError, match="approved SHA-256"):
        experiment.train(args)
    assert not (args.output / "narrow/identity.json").exists()


@pytest.mark.parametrize("damaged", ["trace", "wire"])
def test_resume_requires_exported_replay_from_the_approved_source(experiment_args, damaged):
    args = experiment_args
    dataset = args.output / "narrow/dataset"
    if damaged == "trace":
        (archived,) = dataset.glob("provenance/replays/*/replay_120hz.npz")
        archived.write_bytes(b"another trace")
    else:
        path = dataset / "meta/source_receipts.json"
        value = experiment.load(path)
        (source,) = value["sources"].values()
        source["replay"]["exported_action_sha256"] = "another wire"
        write(path, value)
    with pytest.raises(ValueError, match="packaged replay differs"):
        experiment.train(args)
    assert not (args.output / "narrow/identity.json").exists()


def test_half_written_training_is_preserved(experiment_args, monkeypatch):
    args = experiment_args
    checkpoint = args.output / "narrow" / "checkpoint"
    record = (checkpoint / "training.json").read_bytes()
    (checkpoint / "training.json").unlink()
    old = checkpoint / "partial.log"
    old.write_text("interrupted")

    def rerun(log, command):
        dest = Path(command[command.index("--output") + 1])
        dest.mkdir()
        (dest / "act.safetensors").write_bytes(b"trained weights")
        (dest / "training.json").write_bytes(record)

    monkeypatch.setattr(experiment, "command", rerun)
    experiment.train(args)
    (prior,) = checkpoint.parent.glob(".checkpoint.interrupted-*")
    assert (prior / old.name).read_text() == "interrupted"
    assert (checkpoint / "training.json").read_bytes() == record


def test_matrix_keeps_interrupted_trial_and_rejects_different_checkpoint(tmp_path, monkeypatch):
    trial = argparse.Namespace(
        output=tmp_path / "site" / "101",
        checkpoint_id="original",
        embodiment="fixed",
        condition="B",
        split="sealed",
        seed=101,
    )
    site = {"source": "s", "offset": [0, 0, 0]}
    trial.output.mkdir(parents=True)
    (trial.output / "rollout.mp4").write_bytes(b"partial")

    def run(args):
        args.output.mkdir()
        write(
            args.output / "result.json",
            dict(
                checkpoint="original",
                embodiment="fixed",
                condition="B",
                station_id="s",
                station_offset=site["offset"],
                reset_seed=101,
                split="sealed",
                physical={"knob_hold_120hz": {"samples": 4, "first_gap_tick": 1, "first_loss_tick": None}},
            ),
        )
        (args.output / "rollout.mp4").write_bytes(b"completed")
        np.savez(args.output / "physical.npz", safety_columns=["tick","left_knob_n","right_knob_n","hinge_rad"],
                 safety_120hz=np.c_[np.arange(1, 5), np.tile([3, 3, 0.2], (4, 1))])
        receipt = args.output / "result.json"
        write(
            receipt,
            {
                **json.loads(receipt.read_text()),
                "evidence_sha256": runner.rollout_hashes(args.output),
            },
        )

    monkeypatch.setattr(runner, "run", run)
    assert runner.matrix_trial(trial, site)["checkpoint"] == "original"
    (old,) = trial.output.parent.glob(".101.interrupted-*")
    assert (old / "rollout.mp4").read_bytes() == b"partial"
    trial.checkpoint_id = "different"
    with pytest.raises(ValueError, match="resume binding"):
        runner.matrix_trial(trial, site)
    trial.checkpoint_id = "original"
    (trial.output / "physical.npz").write_bytes(b"different rollout")
    with pytest.raises(ValueError, match="rollout evidence"):
        runner.matrix_trial(trial, site)


def test_policy_receipt_rechecks_measured_substep_loss_after_later_retouch(tmp_path):
    (tmp_path / "rollout.mp4").write_bytes(b"test video")
    np.savez(tmp_path / "physical.npz",
             safety_columns=["tick", "left_knob_n", "right_knob_n", "hinge_rad"],
             safety_120hz=[[1, 3., 3., .2], [2, 0., 3., .2], [3, 3., 3., .2], [4, 3., 3., .2]])
    row = {"evidence_sha256": runner.rollout_hashes(tmp_path),
           "physical": {"knob_hold_120hz": {"samples": 4, "first_gap_tick": 1, "first_loss_tick": None}}}
    write(tmp_path / "result.json", row)
    with pytest.raises(ValueError, match="120 Hz bilateral grip"):
        runner.read_trial(tmp_path)
    row["physical"]["knob_hold_120hz"]["first_loss_tick"] = 2
    write(tmp_path / "result.json", row)
    assert runner.read_trial(tmp_path) == row
