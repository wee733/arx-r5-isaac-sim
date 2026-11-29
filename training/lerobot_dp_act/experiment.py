"""Execute the paired ACT experiment, recording each command and gate on disk."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from door_stack.data.fingerprint import directory_digest
from door_stack.eval.release import score


CONDITIONS = ("narrow", "continuous", "all")
ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def command(path, args):
    args = [str(value) for value in args]
    write(path.with_suffix(".cmd.json"), args)
    with path.open("a") as log:
        subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


@contextmanager
def policy(args, name, socket):
    destination = args.output / name
    cmd = [
        str(args.act_python),
        "scripts/06_serve_policy.py",
        "--backend",
        "act",
        "--checkpoint",
        str(destination / "checkpoint"),
        "--socket",
        str(socket),
        "--horizon",
        "16",
    ]
    write(destination / "policy.cmd.json", cmd)
    with (destination / "server.log").open("a") as log:
        server = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            limit = time.monotonic() + 90
            while not socket.is_socket():
                if server.poll() is not None or time.monotonic() >= limit:
                    raise RuntimeError(f"ACT failed to serve {name}, see {log.name}")
                time.sleep(0.2)
            yield
        finally:
            server.terminate()
            server.wait()
            socket.unlink(missing_ok=True)


def train(args):
    plan = load(args.train_lists)
    for name in CONDITIONS:
        destination = args.output / name
        destination.mkdir(exist_ok=True)
        dataset = destination / "dataset"
        if not dataset.exists():
            command(
                destination / "export.log",
                [
                    sys.executable,
                    "scripts/05_export_and_audit.py",
                    "--stations",
                    args.stations,
                    "--split",
                    "training",
                    "--output",
                    dataset,
                    *plan[name]["sources"],
                ],
            )
        checkpoint = destination / "checkpoint"
        if not (checkpoint / "training.json").is_file():
            cmd = [
                args.act_python,
                "-m",
                "training.lerobot_dp_act.train",
                "--dataset",
                dataset,
                "--output",
                checkpoint,
                "--steps",
                args.steps,
                "--batch-size",
                args.batch_size,
                "--seed",
                args.seed,
            ]
            if name != "all":
                cmd.extend(["--frame-budget", plan["frame_budget"]])
            command(destination / "training.log", cmd)
        write(
            destination / "identity.json",
            dict(
                checkpoint=directory_digest(checkpoint),
                recovery_episodes=plan[name]["recovery_episodes"],
                training=load(checkpoint / "training.json"),
            ),
        )


def evaluate(args, split):
    frozen = load(args.stations)
    socket = args.output / "policy.sock"
    if socket.exists():
        raise FileExistsError(f"policy socket is already in use: {socket}")
    summary = {}
    for name in CONDITIONS:
        dest = args.output / name
        identity = load(dest / "identity.json")
        digest = directory_digest(dest / "checkpoint")
        if digest != identity["checkpoint"]:
            raise ValueError("checkpoint bytes changed after training")
        if not (dest / split / "matrix.json").is_file():
            with policy(args, name, socket):
                command(
                    dest / (split + ".log"),
                    [
                        ROOT / "tools/run_container.sh",
                        "--output",
                        args.output,
                        "--exec",
                        "/isaac-sim/python.sh",
                        "scripts/07_eval_sim.py",
                        "--matrix",
                        "--socket",
                        "/outputs/policy.sock",
                        "--output",
                        f"/outputs/{name}/{split}",
                        "--split",
                        split,
                        "--stations",
                        args.stations,
                        "--condition",
                        "B",
                        "--checkpoint-id",
                        digest,
                    ],
                )
        results = load(dest / split / "matrix.json")
        for row in results:
            video = dest / split / row["station_id"] / str(row["reset_seed"]) / "rollout.mp4"
            if not video.is_file() or video.stat().st_size == 0:
                raise ValueError(f"missing evaluation video: {video}")
        summary[name] = score(results, frozen, split, digest)
    write(args.output / (split + "-scores.json"), summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("stations", "train-lists", "act-python", "output"):
        parser.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=8453)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train(args)
    dev = evaluate(args, "development")
    if dev["all"]["fraction"] < load(args.stations)["config"]["strict_success_fraction"]:
        raise SystemExit(
            "Full-data ACT failed the preregistered development threshold. See development-scores.json."
        )
    evaluate(args, "sealed")
    report = {"stations_sha256": hashlib.sha256(args.stations.read_bytes()).hexdigest()}
    for name in CONDITIONS:
        dest = args.output / name
        report[name] = dict(
            **load(dest / "identity.json"),
            development=load(dest / "development/matrix.json"),
            sealed=load(dest / "sealed/matrix.json"),
        )
    write(args.output / "canary.json", report)
    from door_stack.eval.release import check

    write(
        args.output / "release.json",
        check(args.output / "all/dataset", args.stations, args.output / "canary.json"),
    )


if __name__ == "__main__":
    main()
