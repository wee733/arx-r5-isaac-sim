"""Replay stamped hardware observations through the same inference socket."""

import argparse
from pathlib import Path
import numpy as np
from door_stack.contracts.control import Control
from door_stack.contracts.policy_rpc import PolicyRPC


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--observations",
        type=Path,
        required=True,
        help="NPZ with timestamp_s, state, wrist and ego",
    )
    p.add_argument("--socket", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--condition", choices=list("ABC"), required=True)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    ctrl = Control.load(a.contract, a.condition)
    with np.load(a.observations, allow_pickle=False) as f:
        t, state, wrist, ego = [f[k] for k in ("timestamp_s", "state", "wrist", "ego")]
    if (
        len(t) == 0
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or np.any(np.diff(t) > 1.5 / ctrl.policy_hz)
    ):
        raise ValueError("missing/stale hardware observation")
    if len({len(t), len(state), len(wrist), len(ego)}) != 1:
        raise ValueError("incomplete hardware observation streams")
    rpc = PolicyRPC(a.socket, ctrl.horizon_steps, 30, a.seed)
    try:
        chunks = []
        for i in range(0, len(t), ctrl.replan_steps):
            pair = [max(0, i - 1), i]
            chunks.append(rpc.infer(t[i], state[i], wrist[pair], ego[pair]))
        with a.output.open("xb") as stream:
            np.savez_compressed(stream, timestamp_s=t[:: ctrl.replan_steps], actions=chunks)
    finally:
        rpc.close()
