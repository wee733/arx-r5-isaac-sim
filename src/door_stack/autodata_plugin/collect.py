"""Sim process used by 03 for augmenting the free-space target of a continuous expert."""
import argparse
import math
import json
from pathlib import Path

from door_stack.data.source_provider import make_pregrasp_provider, prepare_seed_provider

__all__ = ["main", "prepare_seed_provider"]


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser()
    for key in ("annotated", "source_audit", "output", "stations", "manifest", "assets", "contract"):
        parser.add_argument("--"+key.replace("_", "-"), required=True, type=Path)
    parser.add_argument("--condition", choices=list("ABC"), required=True)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--disturbance-m", required=True, type=float)
    args = parser.parse_args()
    if not math.isfinite(args.disturbance_m) or args.disturbance_m < 0:
        parser.error("disturbance must be a finite nonnegative displacement")
    args.physics_only, args.replay = False, None
    app = AppLauncher(headless=True, enable_cameras=True, device="cpu").app
    status = 1
    try:
        from door_stack.teacher.collect import run
        provider = make_pregrasp_provider(args.annotated, json.loads(args.source_audit.read_text()),
                                         Path(__file__).resolve().parents[3]/"configs/autodata")
        status = 0 if run(args, pregrasp_provider=provider) else 2
    finally:
        app.close(exit_code=status)
    raise SystemExit(status)


if __name__ == "__main__":
    main()
