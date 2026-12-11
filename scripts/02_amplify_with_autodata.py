import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Replay complete native SkillGen trajectories in parallel")
parser.add_argument("--seeds", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
app = AppLauncher(headless=True, enable_cameras=True, device="cpu").app
from door_sim.datagen.autodata_amplify import run

run(args.seeds, args.output)
app.close()
