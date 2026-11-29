"""Joint GR00T six-dimensional pose flow and two-position gripper classification."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers.feature_extraction_utils import BatchFeature


def validate_gripper_normalization(processor):
    params = processor.state_action_processor.norm_params["new_embodiment"]["action"]["gripper"]
    endpoints = np.asarray([params["min"], params["max"]], dtype=np.float32)
    if not np.array_equal(endpoints, np.array([[0.0], [0.028]], np.float32)):
        raise ValueError("GR00T normalization must map gripper commands 0 and 28 mm to -1 and +1")


class BinaryDoorHead(nn.Module):
    """Train the classifier on the same native encoded observations used during inference."""

    def __init__(self, flow):
        super().__init__()
        self.flow = flow
        # The official processor already drops the raw state. Applying dropout again
        # to the embedding would mask 36% of inputs when the configured rate is 20%.
        self.flow.state_dropout_prob = 0.0
        cfg = flow.config
        self.classifier = nn.Sequential(
            nn.Linear(cfg.backbone_embedding_dim + cfg.input_embedding_dim, 256),
            nn.GELU(),
            nn.Linear(256, cfg.action_horizon),
        )

    def gripper_logits(self, result, mask):
        features = result["backbone_features"]
        mask = mask.unsqueeze(-1).to(dtype=features.dtype)
        pooled = (features * mask).sum(1) / mask.sum(1)
        state = result["state_features"].squeeze(1)
        return self.classifier(torch.cat([pooled, state], dim=-1).to(self.classifier[0].weight))

    def forward(self, backbone_output, action_input):
        labels = (action_input.action[..., 6] > 0).float()
        valid = action_input.action_mask[..., 6].bool()
        pose = BatchFeature(data=dict(action_input))
        pose["action"] = action_input.action.clone()
        pose["action_mask"] = action_input.action_mask.clone()
        pose.action[..., 6] = 0
        pose.action_mask[..., 6] = 0
        result = self.flow(backbone_output, pose)
        logits = self.gripper_logits(result, backbone_output["backbone_attention_mask"])
        bce = F.binary_cross_entropy_with_logits(logits[valid].float(), labels[valid])
        result["loss"] = result["loss"] + bce
        result["gripper_bce"] = bce.detach()
        return result

    def get_action(self, backbone_output, action_input, options=None):
        result = self.flow.get_action(backbone_output, action_input, options)
        logits = self.gripper_logits(result, backbone_output["backbone_attention_mask"])
        result["action_pred"][..., 6] = torch.where(logits > 0, 1.0, -1.0)
        return result
