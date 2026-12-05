import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Collect the five single-station PhysX seeds")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
app = AppLauncher(headless=True, enable_cameras=True, device="cpu").app
from door_sim.datagen.seed_planner import run

run(args.output)
app.close()
