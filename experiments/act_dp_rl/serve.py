import argparse
from pathlib import Path

from door_sim.rpc.policy import serve
from .model import predictor

parser = argparse.ArgumentParser(description="Serve the trained joint-position ACT over a local socket")
parser.add_argument("--checkpoint", required=True, type=Path)
parser.add_argument("--socket", required=True, type=Path)
args = parser.parse_args()
serve(args.socket, predictor(args.checkpoint), "joint_pos")
