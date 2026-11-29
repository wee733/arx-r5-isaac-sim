"""Sim process used by 03 for augmenting the free-space target of a continuous expert."""
import argparse
import json
from pathlib import Path

from door_stack.data.source_provider import make_pregrasp_provider, prepare_seed_provider
from door_stack.contracts.disturbance import displacement_m

__all__ = ["main", "prepare_seed_provider"]


def main():
    parser = argparse.ArgumentParser()
    for key in ("annotated", "source_audit", "output", "stations", "manifest", "assets", "contract"):
        parser.add_argument("--"+key.replace("_", "-"), required=True, type=Path)
    parser.add_argument("--condition", choices=list("ABC"), required=True)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--disturbance-m", required=True, type=displacement_m,
                        help="signed displacement along arm-mount Z, in metres")
    args = parser.parse_args()
    args.physics_only, args.replay = False, None
    from isaaclab.app import AppLauncher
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
