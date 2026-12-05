import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Five policy rollouts from the physical reset")
parser.add_argument("--socket", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--action-space", choices=["joint_pos", "eef_pose"], default="joint_pos")
args = parser.parse_args()
app = AppLauncher(headless=True, enable_cameras=True, device="cpu").app
from door_sim.eval.eval_rollout import run

run(args.output, args.socket, args.action_space)
app.close()
