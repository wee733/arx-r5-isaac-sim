import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Collect five PhysX seeds at the requested installations")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--layout", choices=("nominal", "stratified"), required=True)
parser.add_argument("--resets", type=int, nargs="+", default=(), help="collect these configured reset IDs")
parser.add_argument("--pull-profile", choices=("smoothstep", "joint-speed"), required=True)
args = parser.parse_args()
app = AppLauncher(headless=True, enable_cameras=True, device="cpu").app
from door_sim.datagen.seed_planner import run

run(args.output, args.layout, args.resets, args.pull_profile)
app.close()
