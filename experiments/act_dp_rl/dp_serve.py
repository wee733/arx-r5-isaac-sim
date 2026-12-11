"""Serve one diffusion action per PolicyRPC call with per-episode queues."""

import argparse
from collections import deque
from pathlib import Path
import signal

import cv2
import numpy as np
import torch

from .dp_model import HORIZON, N_OBS_STEPS, SESSION_SEED, decode, network, observations, prior_noise
from .model import resize
from .rpc_session import serve_sessions


class DiffusionSession:
    def __init__(self, model, stats):
        self.model = model
        self.stats = stats
        self.device = stats["state_mean"].device
        self.generator = torch.Generator(device=self.device).manual_seed(SESSION_SEED)
        self.history = deque(maxlen=N_OBS_STEPS)

    @torch.inference_mode()
    def __call__(self, state, wrist, ego):
        frame = (state, wrist, ego)
        if not self.history:
            self.history.append(frame)
        self.history.append(frame)
        states = torch.from_numpy(np.stack([item[0] for item in self.history])).to(
            device=self.device, dtype=torch.float32,
        )
        pixels = np.stack([np.stack((resize(w), resize(e))) for _, w, e in self.history])
        images = torch.from_numpy(pixels).to(self.device)
        batch = observations(states[None], images[None], self.stats)
        sampled = self.model.generate_actions(batch, noise=prior_noise(1, self.generator))[0]
        return decode(sampled, states[-1, :6], self.stats).cpu().numpy()


def checkpoint_statistics(saved):
    stats = saved["statistics"]
    for key, shape in (("state_mean", (20,)), ("state_scale", (20,)),
                       ("min_delta", (HORIZON, 6)), ("max_delta", (HORIZON, 6))):
        value = stats[key]
        if value.shape != shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"invalid checkpoint statistic {key}")
    if (stats["state_scale"] <= 0).any() or (stats["max_delta"] < stats["min_delta"]).any():
        raise ValueError("invalid checkpoint normalization ranges")
    return stats


def stop_server(_signal, _frame):
    raise SystemExit(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda:0"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    saved = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    stats = checkpoint_statistics(saved)
    model = network(None).to(args.device).eval()
    for encoder in model.rgb_encoder:
        encoder.to(memory_format=torch.channels_last)
    model.load_state_dict(saved["weights"])

    signal.signal(signal.SIGINT, stop_server)
    signal.signal(signal.SIGTERM, stop_server)
    serve_sessions(args.socket, lambda: DiffusionSession(model, stats), "joint_pos")


if __name__ == "__main__":
    main()
