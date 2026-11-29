"""Conditional flow matching for pose chunks with a Bernoulli gripper."""

import torch
from lerobot.policies.act.modeling_act import ACT
from torch import nn
from torch.nn import functional as F

from .act import configuration

BACKEND = "flow-binary"
INTEGRATION_STEPS = 8


class FlowPolicy(ACT):
    def __init__(self, horizon, device, history):
        config = configuration(horizon, device, history)
        config.use_vae = False
        super().__init__(config)
        self.action_head = nn.Identity()
        self.gripper_logit = nn.Linear(config.dim_model, 1)
        self.pose_time = nn.Linear(7, config.dim_model)
        self.flow_block = nn.TransformerEncoderLayer(
            config.dim_model,
            config.n_heads,
            config.dim_feedforward,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.velocity_out = nn.Linear(config.dim_model, 6)
        self.to(device)

    def velocity(self, context, pose, time, pad=None):
        tokens = self.pose_time(torch.cat((pose, time.expand_as(pose[..., :1])), dim=-1))
        return self.velocity_out(self.flow_block(context + tokens, src_key_padding_mask=pad))

    def training_loss(self, batch):
        context, _ = super().forward(batch)
        pose = batch["action"][..., :6]
        noise = torch.randn_like(pose)
        t = torch.rand((len(pose), 1, 1), device=pose.device)
        noisy = (1 - t) * noise + t * pose
        velocity = self.velocity(context, noisy, t, batch["action_is_pad"])
        valid = ~batch["action_is_pad"]
        flow_loss = F.mse_loss(velocity[valid], (pose - noise)[valid])
        logits = self.gripper_logit(context).squeeze(-1)
        return flow_loss + F.binary_cross_entropy_with_logits(
            logits[valid], batch["action"][..., 6][valid]
        )

    def deployment_chunk(self, batch, generator=None):
        context, _ = super().forward(batch)
        pose = torch.randn((*context.shape[:2], 6), device=context.device, generator=generator)
        time = context.new_empty((len(context), 1, 1))
        for step in range(INTEGRATION_STEPS):
            pose = (
                pose
                + self.velocity(context, pose, time.fill_(step / INTEGRATION_STEPS))
                / INTEGRATION_STEPS
            )
        return torch.cat((pose, self.gripper_logit(context)), dim=-1)


def load(checkpoint, horizon, device="cuda"):
    import json

    from .binary_act import load_policy

    info = json.loads((checkpoint / "training.json").read_text())
    if info["integration_steps"] != INTEGRATION_STEPS:
        raise ValueError("flow integration step count differs from the checkpoint")
    return load_policy(checkpoint, horizon, device, BACKEND)
