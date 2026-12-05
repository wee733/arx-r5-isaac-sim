"""Train LeRobot ACT on fresh single-station seeds, with independent binary classification of opening."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from door_sim.assets.workcell import load_workcell
from door_sim.env.contract import OPEN
from .model import HORIZON, VIEWS, network, resize, visual_batch


def tensor(x):
    return torch.as_tensor(np.asarray(x), device="cuda", dtype=torch.float32)


def load(paths):
    states, commands, ends = [], [], []
    images = {k: [] for k in VIEWS}
    for path in paths:
        with h5py.File(path) as f:
            q, s = f["action_joint"][:], f["obs/state"][:]
            if (not f.attrs["success"] or s.shape != (len(q), 20) or q.shape[1] != 7
                    or not np.isfinite(s).all() or not np.isfinite(q).all()
                    or not np.isin(q[:, 6], np.array([0., OPEN], dtype=q.dtype)).all()):
                raise ValueError(f"invalid physical seed {path}")
            states.append(s)
            commands.append(q)
            end = len(ends) + len(q)
            ends.extend([end] * len(q))
            for key in VIEWS:
                images[key].extend(resize(p) for p in f[f"obs/{key}_rgb"])
    s, q = np.concatenate(states), np.concatenate(commands)
    s_mean, q_mean = s.mean(axis=0), q[:, :6].mean(axis=0)
    # Standardization epsilon has the same units as each input feature.
    s_scale, q_scale = np.sqrt(s.var(axis=0) + 1e-12), np.sqrt(q[:, :6].var(axis=0) + 1e-12)
    labels = np.column_stack(((q[:, :6]-q_mean)/q_scale, q[:, 6] > 0))
    stats = dict(state_mean=tensor(s_mean), state_scale=tensor(s_scale),
                 joint_mean=tensor(q_mean), joint_scale=tensor(q_scale))
    return (tensor((s-s_mean)/s_scale), tensor(labels), torch.tensor(ends, device="cuda"),
            [torch.from_numpy(np.stack(images[k])).cuda() for k in VIEWS], stats)


def train(seeds, output, steps):
    config, _ = load_workcell()
    paths = [seeds / f"seed-{n}.h5" for n in config["seed_resets"]]
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(1206)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    states, commands, ends, images, statistics = load(paths)
    weights = "ResNet18_Weights.IMAGENET1K_V1"
    model = network(weights).train()
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4, weight_decay=1e-4)
    offsets = torch.arange(HORIZON, device="cuda")
    history = []
    for step in range(1, steps+1):
        anchors = torch.randint(len(states), (24,), device="cuda")
        indices = anchors[:, None] + offsets
        pad = indices >= ends[anchors, None]
        labels = commands[torch.minimum(indices, ends[anchors, None]-1)]
        batch = {"observation.state": states[anchors], "observation.images": [visual_batch(v[anchors]) for v in images],
                 "action": labels, "action_is_pad": pad}
        predictions, (mu, logvar) = model(batch)
        pred, true = predictions[~pad], labels[~pad]
        l1 = F.l1_loss(pred[:, :6], true[:, :6])
        bce = F.binary_cross_entropy_with_logits(pred[:, 6], true[:, 6])
        kl = -.5*(1 + logvar - mu.square() - logvar.exp()).sum(-1).mean()
        loss = l1 + bce + model.config.kl_weight*kl
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if step == 1 or step % 100 == 0 or step == steps:
            point = dict(step=step, joint_l1=l1.item(), grip_bce=bce.item(), kl=kl.item())
            history.append(point)
            print(point, flush=True)
    torch.save({"weights": model.state_dict(), **statistics}, output / "act.pt")
    info = dict(seed=1206, steps=steps, batch_size=24, horizon=HORIZON, visual_weights=weights,
                frozen_backbone=True, frames=len(states), seed_files=[p.name for p in paths], losses=history)
    (output / "training.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    train(args.seeds, args.output, args.steps)
