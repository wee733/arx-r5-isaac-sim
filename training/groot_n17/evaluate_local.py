"""Evaluate one retrieved Slurm GR00T export on the local frozen simulation protocol."""

import argparse
import os
from pathlib import Path

from door_stack.data.auditor import file_digest
from door_stack.data.fingerprint import directory_digest
from door_stack.eval.release import score
from training.lerobot_dp_act.experiment import load, run_matrix, write


def trained_checkpoint(submission_path, receipt_path, checkpoint, stations):
    submission = load(submission_path)
    receipt = load(receipt_path)
    mode = receipt["mode"]
    if (
        mode not in ("frozen_vlm", "lora", "full")
        or receipt["array_job_id"] != submission["slurm_job"].split(";")[0]
        or receipt["relative_checkpoint"] != f"runs/{receipt['job_id']}_{mode}/inference"
        or receipt["manifest_sha256"] != file_digest(submission_path.parent / "MANIFEST.sha256")
        or receipt["training_args"] != load(submission_path.parent / "training_args.json")
        or receipt["stations_sha256"] != file_digest(stations)
        or load(checkpoint / "door_training.json")["mode"] != mode
        or receipt["checkpoint_sha256"] != directory_digest(checkpoint)
    ):
        raise ValueError("checkpoint or protocol differs from the Slurm training receipt")
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("submission", "training-receipt", "checkpoint", "stations", "backbone", "output"):
        p.add_argument("--" + name, required=True, type=lambda s: Path(s).resolve())
    p.add_argument("--policy-python", type=lambda s: Path(s).absolute(), required=True)
    args = p.parse_args()
    receipt = trained_checkpoint(
        args.submission, args.training_receipt, args.checkpoint, args.stations
    )
    args.output.mkdir(parents=True, exist_ok=True)
    if not (args.backbone / "config.json").is_file():
        raise ValueError("missing offline Cosmos-Reason2-2B model configuration")
    model_link = args.output / "nvidia/Cosmos-Reason2-2B"
    model_link.parent.mkdir(exist_ok=True)
    if not model_link.is_symlink():
        model_link.symlink_to(args.backbone, target_is_directory=True)
    if model_link.resolve(strict=True) != args.backbone:
        raise ValueError("model working directory points to a different offline backbone")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1")
    protocol = load(args.stations)
    digest = receipt["checkpoint_sha256"]
    for split in ("development", "sealed"):
        rows = run_matrix(
            args.policy_python,
            "groot",
            args.checkpoint,
            digest,
            args.output,
            args.stations,
            split,
            "fixed",
        )
        scores = score(rows, protocol, split, digest)
        write(args.output / (split + "-scores.json"), dict(training_receipt=receipt, **scores))
        if scores["fraction"] < protocol["config"]["strict_success_fraction"]:
            raise SystemExit(f"GR00T {split} strict success below registered threshold")


if __name__ == "__main__":
    main()
