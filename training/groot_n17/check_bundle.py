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


def decode_media(dataset):
    """Load both views through the pinned GR00T decoder before asking Slurm for GPUs."""
    import numpy as np
    from gr00t.utils.video_utils import get_frames_by_indices

    info = json.loads((dataset / "meta/info.json").read_text())
    for camera in ("wrist", "ego"):
        key = f"observation.images.{camera}"
        path = info["video_path"].format(video_key=key, episode_chunk=0, episode_index=0)
        frame = get_frames_by_indices(str(dataset / path), [0], {"num_ffmpeg_threads": 1})
        if (
            frame.shape != (1, *info["features"][key]["shape"])
            or frame.dtype != np.uint8
            or not np.ptp(frame[0])
        ):
            raise ValueError(f"native GR00T video decoder returned an invalid {camera} input")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--decode-media", action="store_true")
    args = parser.parse_args()
    verify(args.bundle)
    if args.decode_media:
        decode_media(args.bundle / "dataset")
