import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Run the specified station cohort from physical reset")
parser.add_argument("--socket", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--action-space", choices=["joint_pos", "eef_pose"], default="joint_pos")
parser.add_argument("--stations", choices=["nominal", "unseen"], required=True)
args = parser.parse_args()
app = AppLauncher(headless=True, enable_cameras=True, device="cpu").app
from door_sim.eval.eval_rollout import run

try:
    run(args.output, args.socket, args.action_space, args.stations)
finally:
    app.close()
