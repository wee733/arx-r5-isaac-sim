"""Train and measure the diffusion policy on the frozen Round 2 M2 cohort."""

import argparse
from copy import deepcopy
from importlib.metadata import version
import json
from math import cos, pi
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import cv2
import h5py
import numpy as np
import torch

from door_sim.datagen.recording import write_json
from door_sim.env.contract import OPEN
from .dp_model import (
    DELTA_SPAN_FLOOR, HORIZON, IMAGENET_WEIGHTS, N_ACTION_STEPS, N_OBS_STEPS,
    decode, network, observations, prior_noise,
)
from .dr import training_paths
from .model import VIEWS

EPISODES = 105
VAL_EPISODES = 10
FRAMES = 23_104
STEPS = 12_000
BATCH_SIZE = 64
SEED = 1206
EMA_DECAY = 0.995
WARMUP_STEPS = 500
HEAD_LR = 1e-4
BACKBONE_LR = 2e-5
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0


class Cohort(NamedTuple):
    states: torch.Tensor
    history: torch.Tensor
    labels: torch.Tensor
    pad: torch.Tensor
    delta: torch.Tensor
    images: torch.Tensor
    train_frame_end: int


def load_cohort(paths):
    image_bank = torch.empty((FRAMES, len(VIEWS), 224, 224, 3), dtype=torch.uint8, device="cuda")
    states, commands, episode_starts, episode_ends = [], [], [], []
    staging = torch.empty((512, 224, 224, 3), dtype=torch.uint8, pin_memory=True)
    staging_np = staging.numpy()
    start = 0
    train_frame_end = None
    for index, path in enumerate(paths):
        with h5py.File(path, "r") as source:
            state, command = source["obs/state"][:], source["action_joint"][:]
            count = len(state)
            end = start + count
            if (not source.attrs["success"] or not 0 < count <= FRAMES - start
                    or state.shape != (count, 20) or command.shape != (count, 7)
                    or state.dtype != np.float32 or command.dtype != np.float32
                    or not np.isfinite(state).all() or not np.isfinite(command).all()
                    or not np.isin(command[:, 6], np.array([0.0, OPEN], dtype=np.float32)).all()):
                raise ValueError(f"invalid physical episode {path}")
            if count > len(staging):
                staging = torch.empty((count, 224, 224, 3), dtype=torch.uint8, pin_memory=True)
                staging_np = staging.numpy()
            for camera, view in enumerate(VIEWS):
                frames = source[f"obs/{view}_rgb"]
                if frames.shape != (count, 480, 640, 3) or frames.dtype != np.uint8:
                    raise ValueError(f"invalid {view} RGB stream in {path}")
                raw = frames[:]
                for i in range(count):
                    cv2.resize(raw[i], (224, 224), dst=staging_np[i], interpolation=cv2.INTER_AREA)
                image_bank[start:end, camera].copy_(staging[:count])
        states.append(state)
        commands.append(command)
        episode_starts.extend([start] * count)
        episode_ends.extend([end] * count)
        start = end
        if index + 1 == EPISODES - VAL_EPISODES:
            train_frame_end = end
    if start != FRAMES or train_frame_end is None or not 0 < train_frame_end < FRAMES:
        raise ValueError(f"expected {FRAMES} Round 2 M2 frames, found {start}")

    state, command = np.concatenate(states), np.concatenate(commands)
    anchors = np.arange(FRAMES)
    history = np.column_stack((np.maximum(anchors - 1, episode_starts), anchors))
    future = anchors[:, None] + np.arange(HORIZON)
    ends = np.asarray(episode_ends)[:, None]
    pad = future >= ends
    issued = command[np.minimum(future, ends - 1)]
    delta = issued[:, :, :6] - state[:, None, :6]
    train_delta = delta[:train_frame_end]
    train_pad = pad[:train_frame_end]
    minimum = np.empty((HORIZON, 6), dtype=np.float32)
    maximum = np.empty((HORIZON, 6), dtype=np.float32)
    for k in range(HORIZON):
        valid_k = train_delta[~train_pad[:, k], k]
        minimum[k], maximum[k] = valid_k.min(axis=0), valid_k.max(axis=0)
    span = np.maximum(maximum - minimum, DELTA_SPAN_FLOOR)
    labels = np.empty_like(issued)
    scaled_delta = 2.0 * ((delta - minimum) / span) - 1.0
    assert np.isfinite(scaled_delta).all() and np.abs(scaled_delta[:train_frame_end][~train_pad]).max() <= 1.0
    labels[:, :, :6] = np.clip(scaled_delta, -1.0, 1.0)
    labels[:, :, 6] = np.where(issued[:, :, 6] > 0.0, 1.0, -1.0)

    train_state = state[:train_frame_end]
    stats = {
        "state_mean": train_state.mean(axis=0, dtype=np.float64).astype(np.float32),
        "state_scale": np.sqrt(train_state.var(axis=0, dtype=np.float64) + 1e-12).astype(np.float32),
        "min_delta": minimum,
        "max_delta": maximum,
    }
    arrays = tuple(torch.from_numpy(array).cuda() for array in (state, history, labels, pad, delta))
    return Cohort(*arrays, image_bank, train_frame_end), {key: torch.from_numpy(value).cuda() for key, value in stats.items()}


def make_batch(cohort, stats, anchors):
    history_indices = cohort.history[anchors]
    return {
        **observations(cohort.states[history_indices], cohort.images[history_indices], stats),
        "action": cohort.labels[anchors],
        "action_is_pad": cohort.pad[anchors],
    }


def lr_factor(index):
    if index < WARMUP_STEPS:
        return (index + 1) / WARMUP_STEPS
    progress = (index - WARMUP_STEPS) / (STEPS - WARMUP_STEPS)
    return (1.0 + cos(pi * progress)) * 0.5


@torch.inference_mode()
def measure(model, cohort, stats):
    seed = SEED + 1
    generator = torch.Generator(device="cuda").manual_seed(seed)
    val_count = FRAMES - cohort.train_frame_end
    anchors = cohort.train_frame_end + torch.randperm(val_count, generator=generator, device="cuda")[:min(256, val_count)]
    predictions = []
    for indices in anchors.split(16):
        batch = make_batch(cohort, stats, indices)
        predictions.append(model.generate_actions(batch, noise=prior_noise(len(indices), generator)))
    predicted = torch.cat(predictions)
    if not torch.isfinite(predicted).all() or predicted.abs().max() > 1.0:
        raise FloatingPointError("invalid DDIM action reconstruction")
    truth = cohort.labels[anchors, :N_ACTION_STEPS]
    valid = ~cohort.pad[anchors, :N_ACTION_STEPS]
    true_delta = cohort.delta[anchors, :N_ACTION_STEPS]
    pred_delta = decode(predicted, 0.0, stats)[..., :6]
    absolute_error = (pred_delta - true_delta).abs()
    metrics = {
        "split": f"held-out last {VAL_EPISODES} episodes from the Round 2 M2 cohort",
        "seed": seed,
        "anchors": len(anchors),
        "valid_action_steps": int(valid.sum()),
        "joint_mae_rad": absolute_error[valid].mean().item(),
        "per_joint_mae_rad": absolute_error[valid].mean(dim=0).tolist(),
        "k0_joint_mae_rad": absolute_error[:, 0].mean().item(),
        "gripper_accuracy": ((predicted[..., 6] > 0) == (truth[..., 6] > 0))[valid].float().mean().item(),
    }

    one = make_batch(cohort, stats, anchors[:1])
    warmup, samples = 10, 50
    latencies = []
    for _ in range(warmup + samples):
        noise = prior_noise(1, generator)
        torch.cuda.synchronize()
        start = perf_counter()
        model.generate_actions(one, noise=noise)
        torch.cuda.synchronize()
        latencies.append(1000 * (perf_counter() - start))
    measured = np.asarray(latencies[warmup:])
    per_chunk = dict(mean=float(measured.mean()), p50=float(np.median(measured)),
                     p95=float(np.percentile(measured, 95)), max=float(measured.max()))
    latency = {
        "device": torch.cuda.get_device_name(),
        "precision": "float32 with TF32 enabled",
        "scope": "batch-1 generate_actions with normalized inputs and supplied noise",
        "warmup_calls": warmup,
        "measured_calls": samples,
        "ddim_steps": model.num_inference_steps,
        "actions_per_call": N_ACTION_STEPS,
        "single_call_ms": per_chunk,
        "amortized_per_action_ms": {key: value / N_ACTION_STEPS for key, value in per_chunk.items()},
    }
    return metrics, latency


def train(root, output):
    paths = training_paths(root, "m2")
    if len(paths) != EPISODES or len(set(paths)) != EPISODES:
        raise ValueError(f"expected {EPISODES} distinct Round 2 M2 episodes")
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)

    began = perf_counter()
    cohort, stats = load_cohort(paths)
    load_seconds = perf_counter() - began
    print(f"Loaded {EPISODES} episodes and {FRAMES} frames in {load_seconds:.2f} s", flush=True)
    model = network(IMAGENET_WEIGHTS).cuda().train()
    for encoder in model.rgb_encoder:
        encoder.to(memory_format=torch.channels_last).backbone.eval()
    backbone = [p for enc in model.rgb_encoder for p in enc.backbone.parameters() if p.requires_grad]
    backbone_ids = {id(p) for p in backbone}
    trainable = [p for p in model.parameters() if p.requires_grad]
    heads = [p for p in trainable if id(p) not in backbone_ids]
    ema = deepcopy(model).eval()
    averages = [p for p in ema.parameters() if p.requires_grad]
    ema.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [{"params": heads, "lr": HEAD_LR}, {"params": backbone, "lr": BACKBONE_LR}],
        weight_decay=WEIGHT_DECAY, fused=True,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    curve = []
    began = perf_counter()
    for step in range(1, STEPS + 1):
        anchors = torch.randint(cohort.train_frame_end, (BATCH_SIZE,), device="cuda")
        batch = make_batch(cohort, stats, anchors)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.compute_loss(batch)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            torch._foreach_lerp_(averages, trainable, 1.0 - EMA_DECAY)
        if step == 1 or step % 100 == 0:
            point = dict(step=step, epsilon_mse=loss.item(), gradient_norm=grad_norm.item(),
                         elapsed_s=perf_counter() - began)
            curve.append(point)
            print(point, flush=True)
    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    del model, optimizer, scheduler, trainable, averages, heads, backbone, batch

    metrics, latency = measure(ema, cohort, stats)
    checkpoint = output / "dp_m2.pt"
    pending = checkpoint.with_suffix(".pt.partial")
    torch.save({"weights": ema.state_dict(), "statistics": stats}, pending)
    pending.replace(checkpoint)
    receipt = dict(
        lerobot=version("lerobot"), seed=SEED, steps=STEPS, batch_size=BATCH_SIZE,
        images="uint8 GPU storage; 224x224 ImageNet-normalized wrist and ego RGB",
        training_precision="bfloat16 autocast", ema_decay=EMA_DECAY, head_lr=HEAD_LR,
        backbone_lr=BACKBONE_LR, weight_decay=WEIGHT_DECAY, warmup_steps=WARMUP_STEPS,
        lr_schedule="linear warmup then cosine", grad_clip=GRAD_CLIP,
        observation_steps=N_OBS_STEPS, horizon=HORIZON, action_steps=N_ACTION_STEPS,
        visual_weights=IMAGENET_WEIGHTS, frozen_batch_norm=True,
        trainable_backbone_stages=["layer3", "layer4"], delta_span_floor=DELTA_SPAN_FLOOR,
        frames=FRAMES, episodes=[str(path.relative_to(root)) for path in paths],
        load_seconds=load_seconds, train_seconds=curve[-1]["elapsed_s"], peak_cuda_allocated_mib=peak_mib,
        statistics={key: value.tolist() for key, value in stats.items()}, curve=curve,
        offline_denoising=metrics,
    )
    for name, data in (("dp_training.json", receipt), ("dp_latency.json", latency)):
        write_json(output / name, data)
    print(json.dumps({"offline_denoising": metrics, "latency": latency}, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("generated/clean_round2"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if version("lerobot") != "0.4.4":
        parser.error("this experiment requires lerobot==0.4.4")
    train(args.data, args.output)
