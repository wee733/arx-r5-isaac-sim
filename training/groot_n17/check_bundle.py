"""Verify the qualified canary cohort and any locally raw-audited expansion inside a release."""

import argparse
import json
from pathlib import Path

from door_stack.eval.release import check


def verify(bundle):
    settings = json.loads((bundle / "training_input.json").read_text())
    if type(settings["expanded"]) is not bool:
        raise ValueError("training_input.expanded must be a boolean")
    qualified = bundle / ("qualified" if settings["expanded"] else "dataset")
    stations = bundle / "stations.json"
    gate = check(qualified, stations, bundle / "canary.json")
    if gate != json.loads((bundle / "release.json").read_text()):
        raise ValueError("qualification package differs from its original canary receipt")
    if settings["expanded"]:
        from door_stack.data.expansion import check as check_expansion

        scope = check_expansion(qualified, bundle / "dataset", stations)
        if scope["qualified_sha256"] != gate["dataset_sha256"] or scope != json.loads(
            (bundle / "expansion.json").read_text()
        ):
            raise ValueError("expanded training release differs from its local raw-evidence audit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    verify(parser.parse_args().bundle)
