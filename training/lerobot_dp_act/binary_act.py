"""ACT CVAE with separate SE(3) regression and binary gripper heads."""

import json

import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACT
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from .act import configuration, resize
from .relative import REPRESENTATION, absolute_chunk

BACKEND = "act-binary"


COMMANDS_M = np.array([0, 0.028], dtype=np.float32)
CAMERAS = ("wrist", "ego")


def binary_labels(gripper):
    if not np.isin(gripper, COMMANDS_M).all():
        raise ValueError(f"unexpected gripper labels (m): {np.unique(gripper).tolist()}")
    return (gripper == COMMANDS_M[1]).astype(np.float32)


def observation_image(images, index, history):
    if history == 1:
        return images[index]
    return np.concatenate([images[max(0, index - 1)], images[index]], axis=1)


class PoseAndGripper(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.pose = nn.Linear(features, 6)
        self.gripper_logit = nn.Linear(features, 1)

    def forward(self, features):
        return torch.cat((self.pose(features), self.gripper_logit(features)), dim=-1)


class BinaryACT(ACT):
    def __init__(self, horizon, device, history):
        super().__init__(configuration(horizon, device, history))
        self.action_head = PoseAndGripper(self.config.dim_model)
        self.to(device)

    def training_loss(self, batch):
        return objective(self(batch), batch, self.config.kl_weight)[0]

    def deployment_chunk(self, batch, generator=None):
        return self(batch)[0]


def policy_model(backend, horizon, device, history):
    if backend == BACKEND:
        return BinaryACT(horizon, device, history)
    from .flow import BACKEND as FLOW
    from .flow import FlowPolicy

    if backend != FLOW:
        raise ValueError(f"unknown local policy backend: {backend}")
    return FlowPolicy(horizon, device, history)


def objective(outputs, batch, kl_weight):
    prediction, (mu, log_var) = outputs
    valid = ~batch["action_is_pad"]
    predicted = prediction[valid]
    labels = batch["action"][valid]
    pose = F.l1_loss(predicted[:, :6], labels[:, :6])
    logits, opened = predicted[:, 6], labels[:, 6]
    gripper = F.binary_cross_entropy_with_logits(logits, opened)
    loss = pose + gripper
    metrics = {
        "pose_l1": pose,
        "gripper_bce": gripper,
        "gripper_accuracy": ((logits > 0) == opened.bool()).float().mean(),
    }
    if mu is not None:
        kld = (-0.5 * (1 + log_var - mu.square() - log_var.exp())).sum(-1).mean()
        loss = loss + kl_weight * kld
        metrics["kld"] = kld
    return loss, metrics


def load_policy(checkpoint, horizon, device, backend):
    info = json.loads((checkpoint / "training.json").read_text())
    if (
        info["backend"] != backend
        or info["action_representation"] != REPRESENTATION
        or info["horizon"] != horizon
        or info["video_history"] not in (1, 2)
        or not np.array_equal(np.asarray(info["commands_m"], dtype=np.float32), COMMANDS_M)
    ):
        raise ValueError("incompatible binary ACT checkpoint, gripper commands or horizon")
    history = info["video_history"]
    network = policy_model(backend, horizon, device, history).eval()
    network.load_state_dict(load_file(checkpoint / "act.safetensors"))
    state_mean, state_scale, pose_mean, pose_scale = (
        np.asarray(info[key], np.float32)
        for key in ("state_mean", "state_scale", "pose_mean", "pose_scale")
    )
    if (
        any(
            x.shape != (dim,) or not np.isfinite(x).all()
            for x, dim in ((state_mean, 13), (state_scale, 13), (pose_mean, 6), (pose_scale, 6))
        )
        or (state_scale <= 0).any()
        or (pose_scale <= 0).any()
    ):
        raise ValueError("invalid binary ACT normalizers")

    @torch.inference_mode()
    def predict(obs):
        state = obs["state"]
        images = []
        for camera in CAMERAS:
            if len(obs[camera]) < history:
                raise ValueError(f"missing {camera} ACT video history")
            frames = [resize(frame) for frame in obs[camera][-history:]]
            pixels = observation_image(frames, history - 1, history)
            images.append(torch.from_numpy(pixels).permute(2, 0, 1)[None].to(device).float() / 255)
        batch = {
            "observation.state": torch.as_tensor(
                (state - state_mean) / state_scale, device=device
            ).float()[None],
            "observation.images": images,
        }
        raw = network.deployment_chunk(batch)[0].cpu().numpy()
        if not np.isfinite(raw).all():
            raise ValueError("nonfinite ACT pose or gripper logit")
        chunk = np.empty_like(raw)
        chunk[:, :6] = raw[:, :6] * pose_scale + pose_mean
        chunk[:, 6] = COMMANDS_M[(raw[:, 6] > 0).astype(int)]
        return absolute_chunk(state, chunk)

    return predict


def load(checkpoint, horizon, device="cuda"):
    return load_policy(checkpoint, horizon, device, BACKEND)
