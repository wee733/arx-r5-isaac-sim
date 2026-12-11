"""Fit chunk-relative ACT on the specified Round 2 physical cohort."""
import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.nn import functional as F

from door_sim.datagen.recording import write_json
from door_sim.env.contract import OPEN
from .dr import training_paths
from .model import FREE_BITS, HORIZON, KL_WARMUP_FRAC, VIEWS, cvae_kl_loss, network, visual_batch


def chunk_labels(measured, commands, ends):
    indices = np.arange(len(commands))[:, None] + np.arange(HORIZON)
    pad = indices >= ends[:, None]
    future = commands[np.minimum(indices, ends[:, None]-1)]
    delta = future[:, :, :6] - measured[:, None, :6]
    mean = np.zeros((HORIZON, 6), dtype=np.float32)
    scale = np.ones((HORIZON, 6), dtype=np.float32)
    for k in range(HORIZON):
        valid = delta[~pad[:, k], k]
        if len(valid):
            mean[k] = valid.mean(axis=0, dtype=np.float64).astype('f4')
            scale[k] = np.maximum(np.sqrt(valid.var(axis=0, dtype=np.float64) + 1e-12), 1e-4).astype('f4')
    labels = np.concatenate(((delta-mean)/scale, future[:, :, 6:] > 0), axis=-1)
    return labels, pad, mean, scale


def load(paths):
    states, commands, ends, lengths = [], [], [], []
    count = 0
    for path in paths:
        with h5py.File(path) as f:
            q, s = f['action_joint'][:], f['obs/state'][:]
            if (not f.attrs['success'] or q.shape != (len(s), 7) or s.shape[1] != 20
                    or not np.isfinite(s).all() or not np.isfinite(q).all()
                    or not np.isin(q[:, 6], np.array([0., OPEN], dtype=q.dtype)).all()):
                raise ValueError(f'invalid physical training episode {path}')
            states.append(s)
            commands.append(q)
            lengths.append(len(q))
            count += len(q)
            ends.extend([count] * len(q))
    state, command = np.concatenate(states), np.concatenate(commands)
    labels, pad, d_mean, d_scale = chunk_labels(state, command, np.asarray(ends))
    mean = state.mean(axis=0, dtype=np.float64).astype('f4')
    scale = np.sqrt(state.var(axis=0, dtype=np.float64) + 1e-12).astype('f4')
    stats = {k: torch.from_numpy(v).cuda() for k, v in dict(state_mean=mean, state_scale=scale,
                                                             delta_mean=d_mean, delta_scale=d_scale).items()}
    images = [torch.empty((count, 224, 224, 3), dtype=torch.uint8, device='cuda') for _ in VIEWS]
    staging = torch.empty((max(lengths), 224, 224, 3), dtype=torch.uint8, pin_memory=True)
    staging_np = staging.numpy()
    start = 0
    for path, ep_len in zip(paths, lengths, strict=True):
        end = start + ep_len
        with h5py.File(path) as f:
            for name, pixels in zip(VIEWS, images, strict=True):
                raw = f[f'obs/{name}_rgb'][:]
                for i in range(ep_len):
                    cv2.resize(raw[i], (224, 224), dst=staging_np[i], interpolation=cv2.INTER_AREA)
                pixels[start:end].copy_(staging[:ep_len])
        start = end
    return torch.from_numpy((state-mean)/scale).cuda(), torch.from_numpy(labels).cuda(), torch.from_numpy(pad).cuda(), images, stats


def train(root, experiment, output, steps):
    paths = training_paths(root, experiment)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(1206)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    states, targets, padding, images, stats = load(paths)
    weights = 'ResNet18_Weights.IMAGENET1K_V1'
    model = network(weights).train()
    vision = [p for p in model.backbone.parameters() if p.requires_grad]
    head = [p for name, p in model.named_parameters() if not name.startswith('backbone.')]
    optim = torch.optim.AdamW([{'params': vision, 'lr': 2e-5}, {'params': head, 'lr': 1e-4}], weight_decay=1e-4)
    history = []
    warmup_steps = max(1, int(steps * KL_WARMUP_FRAC))
    for step in range(1, steps+1):
        anchors = torch.randint(len(states), (24,), device='cuda')
        labels, pad = targets[anchors], padding[anchors]
        batch = {'observation.state': states[anchors], 'observation.images': [visual_batch(v[anchors]) for v in images],
                 'action': labels, 'action_is_pad': pad}
        predictions, (mu, logvar) = model(batch)
        pred, true = predictions[~pad], labels[~pad]
        l1 = F.l1_loss(pred[:, :6], true[:, :6])
        bce = F.binary_cross_entropy_with_logits(pred[:, 6], true[:, 6])
        kl, kl_loss, active_dims = cvae_kl_loss(mu, logvar, FREE_BITS)
        beta = min(1., step / warmup_steps) * model.config.kl_weight
        loss = l1 + bce + beta*kl_loss
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if step == 1 or step % 100 == 0 or step == steps:
            mae = ((predictions[..., :6]-labels[..., :6]).detach().abs()*stats['delta_scale'])[~pad].mean()
            point = dict(step=step, joint_delta_l1=l1.item(), joint_delta_mae_rad=mae.item(), grip_bce=bce.item(),
                         kl=kl.item(), active_latent_dims=active_dims.item())
            history.append(point)
            print(point, flush=True)
    torch.save({'weights': model.state_dict(), **stats}, output / 'act.pt')
    info = dict(experiment=experiment, seed=1206, steps=steps, batch_size=24, horizon=HORIZON, visual_weights=weights,
                trainable_visual_stages=['layer3','layer4'], vision_lr=2e-5, transformer_lr=1e-4, kl_weight=model.config.kl_weight,
                frames=len(states), episodes=[str(p.relative_to(root)) for p in paths], losses=history)
    write_json(output / 'training.json', info)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--experiment', choices=['m1','m2'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    train(args.data, args.experiment, args.output, args.steps)
