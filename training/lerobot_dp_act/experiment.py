"""Execute the paired ACT experiment, recording each command and gate on disk."""

import argparse
from contextlib import contextmanager
import hashlib
from functools import lru_cache
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

from door_stack.contracts.outputs import resume_output
from door_stack.data.auditor import file_digest
from door_stack.data.fingerprint import directory_digest, fingerprint
from door_stack.eval.release import score
from door_stack.eval.runner import read_trial


CONDITIONS = ("narrow", "continuous", "all")
ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_name(f".{path.name}-{uuid4().hex}.partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def command(path, args):
    args = [str(value) for value in args]
    write(path.with_suffix(".cmd.json"), args)
    with path.open("a") as log:
        subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


@contextmanager
def policy(python, backend, checkpoint, socket):
    destination = socket.parent
    cmd = [
        str(python),
        str(ROOT / "scripts/06_serve_policy.py"),
        "--backend",
        backend,
        "--checkpoint",
        str(checkpoint),
        "--socket",
        socket.name,
        "--horizon",
        "16",
    ]
    write(destination / "policy.cmd.json", cmd)
    with (destination / "server.log").open("a") as log:
        env = os.environ.copy()
        path = [str(ROOT / "src"), str(ROOT)]
        if "PYTHONPATH" in env:
            path.extend(str(Path(p).resolve()) for p in env["PYTHONPATH"].split(os.pathsep))
        env["PYTHONPATH"] = os.pathsep.join(path)
        server = subprocess.Popen(
            cmd, cwd=socket.parent, env=env, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            limit = time.monotonic() + (300 if backend == "groot" else 90)
            while not socket.is_socket():
                if server.poll() is not None or time.monotonic() >= limit:
                    raise RuntimeError(f"{backend} failed to serve {checkpoint}, see {log.name}")
                time.sleep(0.2)
            yield
        finally:
            server.terminate()
            server.wait()
            socket.unlink(missing_ok=True)


def verify_source_files(group, digest):
    sources = group["sources"]
    bindings = group["source_bindings"]
    if (not sources or len(sources) != len(set(sources))
            or sources != [row["path"] for row in bindings]):
        raise ValueError("selected source list differs from approved paths")
    for row in bindings:
        path = Path(row["path"])
        files = (
            (path, "source_hdf5_sha256"),
            (path.parent / "wire_actions.npy", "exported_action_sha256"),
            (path.parent / "replay_120hz.npz", "trace_sha256"),
        )
        for file, key in files:
            if digest(file) != row[key]:
                raise ValueError(f"{row['source_id']} {file.name} differs from the approved SHA-256")


def train(args):
    plan = load(args.train_lists)
    # A bad input in the final group must stop the entire paired experiment.
    source_digest = lru_cache(maxsize=None)(file_digest)
    for name in CONDITIONS:
        verify_source_files(plan[name], source_digest)
    stations_digest = file_digest(args.stations)
    parents = {source_digest(path) for path in args.parent_source}
    parent_flags = [item for path in args.parent_source for item in ("--parent-source", path)]
    for name in CONDITIONS:
        if name != CONDITIONS[0]:
            # Previous groups can train for hours before these files are opened.
            verify_source_files(plan[name], file_digest)
        destination = args.output / name
        destination.mkdir(parents=True, exist_ok=True)
        dataset = destination / "dataset"
        sources = plan[name]["sources"]
        bindings = plan[name]["source_bindings"]
        requested = [row["source_hdf5_sha256"] for row in bindings]
        with resume_output(dataset, "meta/audit.json") as complete:
            if not complete:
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
                        *parent_flags,
                        *sources,
                    ],
                )
            audit = load(dataset / "meta/audit.json")
            receipts = load(dataset / "meta/source_receipts.json")
            packaged_parents = {
                path.parent.name: file_digest(path)
                for path in (dataset / "provenance/parents").glob("*/episode.h5")
            }
            if packaged_parents != {sha: sha for sha in parents}:
                raise ValueError(f"{name} parent demonstration differs from the requested provenance")
            exported = {
                e["source_sha256"]: dict(
                    source_id=e["source_id"],
                    station_offset=e["station_offset"],
                    recovery=e["recovery_frames"] > 0,
                )
                for e in audit["episodes"]
            }
            if (
                requested != list(exported)
                or audit["split"] != "training"
                or receipts["stations_sha256"] != stations_digest
            ):
                raise ValueError(
                    f"{name} export differs from the requested sources or station manifest"
                )
            for row in bindings:
                source_hash = row["source_hdf5_sha256"]
                replay = receipts["sources"][source_hash]["replay"]
                trace = dataset / "provenance/replays" / source_hash / "replay_120hz.npz"
                if (exported[source_hash]["source_id"] != row["source_id"]
                        or replay["source_hdf5_sha256"] != source_hash
                        or replay["exported_action_sha256"] != row["exported_action_sha256"]
                        or file_digest(trace) != row["trace_sha256"]):
                    raise ValueError(f"{name} packaged replay differs from approval for {row['source_id']}")
            recoveries = sum(site["recovery"] for site in exported.values())
            if recoveries != plan[name]["recovery_episodes"]:
                raise ValueError(f"{name} recovery source count differs from the requested plan")
            info = load(dataset / "meta/info.json")
            expected = dict(
                seed=args.seed,
                steps=args.steps,
                batch_size=args.batch_size,
                training_sources=exported,
                training_dataset_fingerprint=fingerprint(dataset),
                frames=info["total_frames"] if name == "all" else plan["frame_budget"],
            )

        checkpoint = destination / "checkpoint"
        identity_path = destination / "identity.json"
        with resume_output(checkpoint, "training.json") as complete:
            if not complete:
                if identity_path.exists():
                    raise ValueError(f"{name} published checkpoint is incomplete")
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
            meta = load(checkpoint / "training.json")
            expected["weights_sha256"] = file_digest(checkpoint / "act.safetensors")
            for key, value in expected.items():
                if meta[key] != value:
                    raise ValueError(
                        f"{name} checkpoint differs from request or recorded bytes: {key}"
                    )
            identity = dict(
                checkpoint=directory_digest(checkpoint),
                recovery_episodes=recoveries,
                training=meta,
            )
            if identity_path.exists() and load(identity_path) != identity:
                raise ValueError(f"{name} checkpoint differs from its published identity")
            write(identity_path, identity)


def run_matrix(python, backend, checkpoint, digest, dest, stations, split, embodiment):
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dest / "stations.json"
    if manifest.exists():
        if manifest.read_bytes() != stations.read_bytes():
            raise ValueError(f"matrix uses a different station manifest: {dest}")
    else:
        shutil.copyfile(stations, manifest)
    if not (dest / split / "matrix.json").is_file():
        socket = dest / f"policy-{uuid4().hex}.sock"
        with policy(python, backend, checkpoint, socket):
            command(
                dest / (split + ".log"),
                [
                    "bash", ROOT / "tools/run_container.sh", "--output", dest,
                    "--exec", "/isaac-sim/python.sh", "scripts/07_eval_sim.py",
                    "--matrix", "--socket", f"/outputs/{socket.name}",
                    "--output", f"/outputs/{split}", "--split", split,
                    "--stations", "/outputs/stations.json", "--embodiment", embodiment,
                    "--condition", "B", "--checkpoint-id", digest,
                ],
            )
    results = load(dest / split / "matrix.json")
    for row in results:
        trial = dest / split / row["station_id"] / str(row["reset_seed"])
        if read_trial(trial) != row:
            raise ValueError(f"matrix differs from the measured rollout in {trial}")
    return results


def evaluate(args, split):
    from door_stack.eval.report import write_report

    frozen = load(args.stations)
    summary = {}
    trials = {}
    for name in CONDITIONS:
        dest = args.output / name
        identity = load(dest / "identity.json")
        digest = directory_digest(dest / "checkpoint")
        if digest != identity["checkpoint"]:
            raise ValueError("checkpoint bytes changed after training")
        results = run_matrix(args.act_python, "act", dest / "checkpoint", digest,
                             dest, args.stations, split, "fixed")
        summary[name] = score(results, frozen, split, digest)
        trials[name] = [(row, dest / split / row["station_id"] / str(row["reset_seed"]))
                        for row in results]
    write_report(args.output, split, summary, trials)
    write(args.output / (split + "-scores.json"), summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--act-python", type=lambda s: Path(s).absolute(), required=True)
    for key in ("stations", "train-lists", "output"):
        parser.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--parent-source", action="append", type=lambda s: Path(s).resolve(),
                        default=[], help="qualified demonstrations referenced only as provenance")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=8453)
    args = parser.parse_args()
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
