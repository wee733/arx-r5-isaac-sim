"""LeRobot diffusion with a current-frame anchor for the whole action chunk."""

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionModel
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE
from torch import nn

from .model import VIEWS, visual_batch

N_OBS_STEPS = 2
HORIZON = 16
N_ACTION_STEPS = 2
SESSION_SEED = 1206
DELTA_SPAN_FLOOR = 1e-4
IMAGENET_WEIGHTS = "ResNet18_Weights.IMAGENET1K_V1"


class AnchorDiffusion(DiffusionModel):
    def generate_actions(self, batch, noise=None):
        # LeRobot labels slot 0 at the oldest observation. Our labels start at
        # the newest observation, so the execution window starts at slot 0.
        condition = self._prepare_global_conditioning(batch)
        trajectory = self.conditional_sample(condition.shape[0], global_cond=condition, noise=noise)
        return trajectory[:, :self.config.n_action_steps]


def network(pretrained_weights):
    camera = PolicyFeature(FeatureType.VISUAL, (3, 224, 224))
    config = DiffusionConfig(
        input_features={
            OBS_STATE: PolicyFeature(FeatureType.STATE, (20,)),
            **{f"{OBS_IMAGES}.{view}": camera for view in VIEWS},
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        n_obs_steps=N_OBS_STEPS, horizon=HORIZON, n_action_steps=N_ACTION_STEPS,
        vision_backbone="resnet18", pretrained_backbone_weights=pretrained_weights,
        use_group_norm=False, spatial_softmax_num_keypoints=32, crop_shape=None,
        resize_shape=None, use_separate_rgb_encoder_per_camera=True,
        noise_scheduler_type="DDIM", num_train_timesteps=100, num_inference_steps=16,
        down_dims=(256, 512, 1024), kernel_size=5, n_groups=8, diffusion_step_embed_dim=128,
        use_film_scale_modulation=True, do_mask_loss_for_padding=True,
        prediction_type="epsilon", clip_sample=True, clip_sample_range=1.0,
    )
    config.validate_features()
    model = AnchorDiffusion(config)
    for encoder in model.rgb_encoder:
        backbone = encoder.backbone
        backbone[:6].requires_grad_(False)  # conv1 through layer2 in LeRobot's ResNet18.
        for module in backbone.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.requires_grad_(False)
    return model


def observations(state, pixels, stats):
    # ACT and DP use the same RGB resizing and ImageNet normalization.
    images = visual_batch(pixels.flatten(0, 2)).unflatten(0, pixels.shape[:3])
    return {
        OBS_STATE: (state - stats["state_mean"]) / stats["state_scale"],
        OBS_IMAGES: images,
    }


def prior_noise(batch_size, generator):
    return torch.randn(batch_size, HORIZON, 7, device=generator.device, generator=generator)


def delta_span(stats):
    return (stats["max_delta"] - stats["min_delta"]).clamp_min(DELTA_SPAN_FLOOR)


def decode(chunk, measured, stats):
    steps = chunk.shape[-2]
    unit = (chunk + 1.0) * 0.5
    joints = unit[..., :6] * delta_span(stats)[:steps] + stats["min_delta"][:steps] + measured
    return torch.cat((joints, unit[..., 6:].clamp(0.0, 1.0)), dim=-1)
