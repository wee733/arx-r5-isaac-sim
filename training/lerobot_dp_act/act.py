"""LeRobot ACT with the fixed-arm state, RGB and action preprocessing."""

import json
from pathlib import Path
import cv2
import numpy as np
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from safetensors.torch import load_file
from .relative import absolute_chunk, REPRESENTATION


HEIGHT, WIDTH = 96, 128


def configuration(horizon, device, video_history=1):
    rgb = PolicyFeature(FeatureType.VISUAL, (3, HEIGHT, WIDTH * video_history))
    return ACTConfig(
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (13,)),
            "observation.images.wrist": rgb,
            "observation.images.ego": rgb,
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        chunk_size=horizon,
        n_action_steps=horizon,
        dim_model=128,
        dim_feedforward=512,
        n_heads=4,
        n_encoder_layers=2,
        n_decoder_layers=1,
        n_vae_encoder_layers=2,
        latent_dim=16,
        pretrained_backbone_weights=None,
        device=device,
    )


def model(horizon, device):
    return ACTPolicy(configuration(horizon, device)).to(device)


def resize(rgb):
    return cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def load(checkpoint: Path, horizon):
    info = json.loads((checkpoint / "training.json").read_text())
    if info["backend"] != "lerobot_act":
        raise ValueError("expected a continuous ACT checkpoint")
    if info["horizon"] != horizon:
        raise ValueError("checkpoint and requested horizon differ")
    if info["action_representation"] != REPRESENTATION:
        raise ValueError("ACT checkpoint uses a different action representation")
    device = "cuda"
    policy = model(horizon, device).eval()
    policy.load_state_dict(load_file(checkpoint / "act.safetensors"))

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    def predict(obs):
        state = (obs["state"] - info["state_mean"]) / np.asarray(info["state_scale"])
        batch = {"observation.state": tensor(state)[None]}
        for key in ("ego", "wrist"):
            pixels = resize(obs[key][-1]).transpose(2, 0, 1)
            batch["observation.images." + key] = tensor(pixels)[None] / 255
        with torch.inference_mode():
            chunk = policy.predict_action_chunk(batch)[0].cpu().numpy()
        return absolute_chunk(obs["state"], chunk * info["action_scale"] + info["action_mean"])

    return predict
