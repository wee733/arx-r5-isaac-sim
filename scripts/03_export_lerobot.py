import argparse
from pathlib import Path
from door_sim.datagen.lerobot_export import export

parser = argparse.ArgumentParser(description="Export successful physical episodes to LeRobot v3")
parser.add_argument("--input", required=True, type=Path, nargs="+")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--action-space", choices=["joint_pos", "eef_pose"], default="joint_pos")
args = parser.parse_args()
export(args.input, args.output, args.action_space)
