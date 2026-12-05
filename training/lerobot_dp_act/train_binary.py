"""Train the binary-gripper ACT using fixed training-region validation and patience."""

import argparse
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import save_file

from door_stack.data.fingerprint import file_digest

from .binary_act import BACKEND, CAMERAS, COMMANDS_M, objective, observation_image, policy_model
from .binary_data import load_corpus
from .flow import BACKEND as FLOW
from .flow import INTEGRATION_STEPS
from .relative import REPRESENTATION
from .train import scale


def windows(rng, groups, weights, count):
    weights = np.where([len(group) > 0 for group in groups], weights, 0.0)
    selection = rng.choice(len(groups), count, p=weights / weights.sum())
    draws = [
        g[rng.integers(len(g), size=np.count_nonzero(selection == i))]
        for i, g in enumerate(groups)
        if (selection == i).any()
    ]
    return np.concatenate(draws)


def normalize_fit(clips, train_groups):
    anchors = np.concatenate(train_groups)
    states, poses = [], []
    for i in np.unique(anchors[:, 0]):
        frames = anchors[anchors[:, 0] == i, 1]
        state, relative, pad, _ = clips[i]
        states.append(state[frames])
        poses.append(relative[frames][~pad[frames]][:, :6])
    return (*scale(np.concatenate(states)), *scale(np.concatenate(poses)))


def batch_for(clips, anchors, normalization, history, device):
    state_mean, state_scale, pose_mean, pose_scale = normalization
    states, actions, masks = [], [], []
    views = {key: [] for key in CAMERAS}
    for i, frame in anchors:
        state, relative, pad, images = clips[i]
        states.append((state[frame] - state_mean) / state_scale)
        target = relative[frame].copy()
        target[:, :6] = (target[:, :6] - pose_mean) / pose_scale
        actions.append(target)
        masks.append(pad[frame])
        for camera in CAMERAS:
            views[camera].append(observation_image(images[camera], frame, history))

    def to_tensor(items):
        return torch.from_numpy(np.stack(items)).to(device)

    return {
        "observation.state": to_tensor(states),
        "action": to_tensor(actions),
        "action_is_pad": to_tensor(masks),
        "observation.images": [
            to_tensor(views[key]).permute(0, 3, 1, 2).float() / 255 for key in CAMERAS
        ],
    }


@torch.inference_mode()
def evaluate(network, batches, seed):
    network.eval()
    totals = {"pose_l1": 0.0, "gripper_bce": 0.0, "gripper_accuracy": 0.0}
    count = 0
    generator = torch.Generator(device=next(network.parameters()).device).manual_seed(seed)
    for batch in batches:
        predicted = network.deployment_chunk(batch, generator)
        _, metrics = objective((predicted, (None, None)), batch, network.config.kl_weight)
        n = int((~batch["action_is_pad"]).sum())
        for name in totals:
            totals[name] += n * metrics[name].item()
        count += n
    return {name: total / count for name, total in totals.items()}


def fit(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    fit_rng, val_rng = [
        np.random.default_rng(seq) for seq in np.random.SeedSequence(args.seed).spawn(2)
    ]
    clips, train_groups, val_groups, datasets, fit_ids, val_ids, fps = load_corpus(
        args.dataset, args.mixture, args.cache, args.video_history, args.seed
    )
    normalization = normalize_fit(clips, train_groups)
    weights = np.array([d["weight"] for d in datasets])
    val_windows = windows(val_rng, val_groups, weights, args.validation_windows)
    horizon = round(fps * 8 / 15)
    network = policy_model(args.backend, horizon, args.device, args.video_history)
    optimizer = torch.optim.AdamW(network.parameters(), lr=args.lr, weight_decay=1e-4)

    def batch(anchors):
        return batch_for(clips, anchors, normalization, args.video_history, args.device)

    report = {
        "backend": args.backend,
        "action_representation": REPRESENTATION,
        "optimizer": "AdamW",
        "learning_rate": args.lr,
        "seed": args.seed,
        "fps": fps,
        "batch_size": args.batch_size,
        "horizon": horizon,
        "video_history": args.video_history,
        "commands_m": COMMANDS_M.tolist(),
        "datasets": datasets,
        "fit_source_sha256": fit_ids,
        "validation_source_sha256": val_ids,
        "fit_anchors": [len(g) for g in train_groups],
        "validation_anchors": [len(g) for g in val_groups],
        "validation_windows": args.validation_windows,
        "min_steps": args.min_steps,
        "max_steps": args.max_steps,
        "eval_every": args.eval_every,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "history": [],
    }
    if args.backend == FLOW:
        report["integration_steps"] = INTEGRATION_STEPS
    report.update(
        zip(
            ("state_mean", "state_scale", "pose_mean", "pose_scale"),
            (a.tolist() for a in normalization),
            strict=True,
        )
    )
    best_score = patience_score = float("inf")
    best_step = stale = 0
    # Validation batches are deterministic. Materialize one at a time to bound memory.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        staged = Path(directory) / "checkpoint"
        staged.mkdir()
        best = staged / "act.safetensors"
        for step in range(1, args.max_steps + 1):
            network.train()
            b = batch(windows(fit_rng, train_groups, weights, args.batch_size))
            optimizer.zero_grad(set_to_none=True)
            loss = network.training_loss(b)
            if not torch.isfinite(loss):
                raise ValueError(f"nonfinite training objective at update {step}")
            loss.backward()
            optimizer.step()
            if step % args.eval_every and step != args.max_steps:
                continue
            metrics = evaluate(
                network,
                (
                    batch(val_windows[j : j + args.batch_size])
                    for j in range(0, len(val_windows), args.batch_size)
                ),
                args.seed,
            )
            score = metrics["pose_l1"] + metrics["gripper_bce"]
            if not np.isfinite(score):
                raise ValueError(f"nonfinite validation objective at update {step}")
            if score < best_score:
                best_score, best_step = score, step
                save_file(
                    {name: v.cpu().contiguous() for name, v in network.state_dict().items()}, best
                )
            if score < patience_score - args.min_delta:
                patience_score, stale = score, 0
            elif step >= args.min_steps:
                stale += 1
            row = dict(step=step, train_loss=loss.item(), validation_score=score, **metrics)
            report["history"].append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
            if step >= args.min_steps and stale >= args.patience:
                break
        report.update(
            converged=step >= args.min_steps and stale >= args.patience,
            best_step=best_step,
            best_score=best_score,
            steps=step,
            weights_sha256=file_digest(best),
        )
        (staged / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staged.rename(args.output)
    return report


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--backend", choices=(BACKEND, FLOW), default=BACKEND)
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--dataset", type=Path)
    data.add_argument("--mixture", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True, help="shared resized camera cache")
    p.add_argument("--video-history", type=int, choices=(1, 2), default=1)
    p.add_argument("--seed", type=int, default=8453)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-steps", type=int, default=2000)
    p.add_argument("--max-steps", type=int, default=16000)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--min-delta", type=float, default=0.002)
    p.add_argument("--validation-windows", type=int, default=512)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    if (
        min(
            args.batch_size,
            args.min_steps,
            args.eval_every,
            args.patience,
            args.validation_windows,
        )
        < 1
        or args.max_steps < args.min_steps
        or not 0 < args.lr < 1
        or not 0 <= args.min_delta < 1
    ):
        p.error("invalid training or convergence settings")
    if args.output.exists():
        p.error("checkpoint output exists; choose a fresh path")
    result = fit(args)
    print(json.dumps({k: result[k] for k in ("steps", "best_step", "converged")}), flush=True)
    if not result["converged"]:
        raise SystemExit("training budget reached before validation plateau")


if __name__ == "__main__":
    main()
