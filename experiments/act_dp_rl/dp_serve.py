"""Serve diffusion action chunks per PolicyRPC call with per-episode history."""

import argparse
from collections import deque
from pathlib import Path
import signal

import cv2
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE
import numpy as np
import torch

from door_sim.rpc.policy import serve_sessions
from .dp_model import HORIZON, N_OBS_STEPS, SESSION_SEED, decode, network, observations, prior_noise
from .model import resize


class DiffusionSession:
    def __init__(self, model, stats):
        self.model = model
        self.stats = stats
        self.device = stats["state_mean"].device
        self.generator = torch.Generator(device=self.device).manual_seed(SESSION_SEED)
        self.history = deque(maxlen=N_OBS_STEPS)

    @torch.inference_mode()
    def __call__(self, state, wrist, ego):
        state_t = torch.from_numpy(state).to(device=self.device, dtype=torch.float32)
        pixels = np.stack((resize(wrist), resize(ego)))
        images_t = torch.from_numpy(pixels).to(self.device)
        encoded = observations(state_t[None, None], images_t[None, None], self.stats)
        entry = (encoded[OBS_STATE][0, 0], encoded[OBS_IMAGES][0, 0])
        if not self.history:
            self.history.extend([entry] * N_OBS_STEPS)
        else:
            self.history.append(entry)
        batch = {
            OBS_STATE: torch.stack([item[0] for item in self.history])[None],
            OBS_IMAGES: torch.stack([item[1] for item in self.history])[None],
        }
        sampled = self.model.generate_actions(batch, noise=prior_noise(1, self.generator))[0]
        return decode(sampled, state_t[:6], self.stats).cpu().numpy()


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
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    stats = {key: value.to(args.device) for key, value in checkpoint_statistics(saved).items()}
    model = network(None).to(args.device).eval()
    for encoder in model.rgb_encoder:
        encoder.to(memory_format=torch.channels_last)
    model.load_state_dict(saved["weights"])
    del saved

    signal.signal(signal.SIGINT, stop_server)
    signal.signal(signal.SIGTERM, stop_server)
    serve_sessions(args.socket, lambda: DiffusionSession(model, stats), "joint_pos")


if __name__ == "__main__":
    main()
