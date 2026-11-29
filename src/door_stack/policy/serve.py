import argparse
import random
from importlib import import_module
from pathlib import Path

import numpy as np

from door_stack.contracts.policy_rpc import serve
from door_stack.data.fingerprint import directory_digest


def seed_backend(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    p = argparse.ArgumentParser(
        description="Serve a mount-frame policy over a private Unix socket"
    )
    p.add_argument(
        "--backend",
        choices=(
            "act",
            "act-discrete-gripper",
            "act-binary",
            "flow-binary",
            "groot",
            "groot-binary",
            "dp",
            "wam",
        ),
        required=True,
    )
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--socket", type=Path, required=True)
    p.add_argument("--horizon", type=int, required=True)
    p.add_argument(
        "--factory", help="module:function(checkpoint, horizon) for an optional DP/WAM backend"
    )
    args = p.parse_args()
    if args.backend == "act":
        from training.lerobot_dp_act.gripper import MANIFEST

        if (args.checkpoint / MANIFEST).exists():
            p.error("select act-discrete-gripper for a discrete-gripper checkpoint")
        from training.lerobot_dp_act.act import load as factory
    elif args.backend == "act-discrete-gripper":
        from training.lerobot_dp_act.gripper import load as factory
    elif args.backend == "act-binary":
        from training.lerobot_dp_act.binary_act import load as factory
    elif args.backend == "groot-binary":
        from door_stack.policy.groot import load_binary as factory
    elif args.backend == "flow-binary":
        from training.lerobot_dp_act.flow import load as factory
    elif args.backend == "groot":
        from door_stack.policy.groot import load as factory
    else:
        if not args.factory:
            p.error("DP/WAM requires its installed backend factory")
        module, name = args.factory.split(":")
        factory = getattr(import_module(module), name)
    digest = directory_digest(args.checkpoint)
    print(f"Loading {args.backend} checkpoint {digest}", flush=True)
    serve(
        args.socket,
        factory(args.checkpoint, args.horizon),
        args.horizon,
        60.0,
        digest,
        seed_backend,
    )
