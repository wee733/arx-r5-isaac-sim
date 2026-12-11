"""Serve one action-chunking student session per Unix socket connection."""
import argparse
from pathlib import Path
import signal

import torch

from door_sim.rpc.policy import serve_sessions
from .dagger_model import HORIZON, StudentSession, load_student


def terminate(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--exec-horizon", type=int, choices=range(1, HORIZON + 1), default=HORIZON)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, terminate)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    try:
        model = load_student(args.checkpoint, args.device)
        serve_sessions(args.socket, lambda: StudentSession(model, args.device, args.exec_horizon), "joint_pos")
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
