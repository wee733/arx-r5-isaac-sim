import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Collect five PhysX seeds at the requested installations")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--layout", choices=("nominal", "stratified"), required=True)
args = parser.parse_args()
app = AppLauncher(headless=True, enable_cameras=True, device="cpu").app
from door_sim.datagen.seed_planner import run

run(args.output, args.layout)
app.close()
