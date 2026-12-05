"""Freeze the admission ledgers and the exact paired cohorts for a local ACT experiment."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp

from door_stack.contracts.outputs import resume_output
from door_stack.data.fingerprint import file_digest
from door_stack.data.campaign import order


INPUTS = ("stations.json", "training-order.json", "campaign-ledger.json", "substep-ledger.json")
OUTPUTS = ("coverage.json", "train-lists.json")


def read(path):
    return json.loads(path.read_text())


def verify(directory, stations, schedule):
    saved = read(directory / "manifest.json")
    actual = {name: file_digest(directory / name) for name in (*INPUTS, *OUTPUTS)}
    if saved["sha256"] != actual:
        raise ValueError("frozen acquisition files differ from their manifest")
    if (actual["stations.json"] != file_digest(stations)
            or actual["training-order.json"] != file_digest(schedule)):
        raise ValueError("station split or training order differs from the frozen acquisition")
    if read(directory / "training-order.json") != order(read(directory / "stations.json")):
        raise ValueError("training schedule differs from the preregistered station order")


def freeze(campaign, stations, schedule, attempt_ledger, substep_ledger, output):
    with resume_output(output, "manifest.json") as complete:
        if complete:
            verify(output, stations, schedule)
            return
        staging = Path(mkdtemp(prefix=f".{output.name}.pending-", dir=output.parent))
        print(f"Checking acquisition in {staging}", flush=True)
        for name, source in zip(INPUTS, (stations, schedule, attempt_ledger, substep_ledger), strict=True):
            shutil.copyfile(source, staging / name)
        attempts = read(staging / "campaign-ledger.json")
        measured = read(staging / "substep-ledger.json")
        candidates = {name for name, row in attempts["rows"].items()
                      if row["accepted"] and row["audit"]["parent_source_ids"]}
        passed = set(measured["accepted_source_ids"])
        completed = passed | set(measured["rejected_source_ids"])
        if not (passed <= candidates <= completed <= attempts["rows"].keys()):
            raise ValueError("acquisition ledgers disagree on the completed AutoData sources")
        argv = [sys.executable, "-m", "door_stack.data.coverage", "--campaign", str(campaign),
                "--attempt-ledger", str(staging / "campaign-ledger.json"),
                "--substep-ledger", str(staging / "substep-ledger.json"),
                "--stations", str(staging / "stations.json"), "--order", str(staging / "training-order.json"),
                "--output", str(staging), "--train-lists"]
        subprocess.run(argv, check=True)
        manifest = {"sha256": {name: file_digest(staging / name) for name in (*INPUTS, *OUTPUTS)},
                    "coverage_command": argv}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        verify(staging, stations, schedule)
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "stations", "order", "attempt-ledger", "substep-ledger", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    freeze(args.campaign, args.stations, args.order, args.attempt_ledger, args.substep_ledger, args.output)


if __name__ == "__main__":
    main()
