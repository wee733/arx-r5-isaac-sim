"""Dual-view spatial CVAE predicting joint-position action chunks."""
from collections import deque

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

HORIZON = 16
EXEC_HORIZON = HORIZON
HISTORY = 4
D_MODEL = 128
N_HEADS = 4
DIM_FF = 512
ENC_LAYERS = 2
DEC_LAYERS = 1
VAE_LAYERS = 2
LATENT_DIM = 16
FREE_BITS = 0.05
KL_WARMUP_FRAC = 0.2
_IMAGENET_NORM = {}


def resize(view):
    return cv2.resize(view, (224, 224), interpolation=cv2.INTER_AREA)


def resize_views(wrist, ego):
    return np.stack([[resize(w), resize(e)] for w, e in zip(wrist, ego, strict=True)])


def visual_batch(pixels):
    x = pixels.permute(0, 3, 1, 2).to(torch.float32)
    key = (x.device, x.dtype)
    norm = _IMAGENET_NORM.get(key)
    if norm is None:
        mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
        std = x.new_tensor([.229, .224, .225])[None, :, None, None]
        norm = (1. / (255. * std), -mean / std)
        _IMAGENET_NORM[key] = norm
    scale, bias = norm
    return x.mul_(scale).add_(bias)


def cvae_kl_loss(mu, logvar, free_bits=FREE_BITS):
    kl_per_dim = .5 * (mu.square() + logvar.exp() - 1. - logvar)
    mean_per_dim = kl_per_dim.mean(dim=0)
    kl = kl_per_dim.sum(dim=-1).mean()
    kl_loss = mean_per_dim.clamp_min(free_bits).sum()
    active_dims = (mean_per_dim > free_bits).sum().to(mu.dtype)
    return kl, kl_loss, active_dims


def spatial_position():
    """Row-major 7x7 sine and cosine embeddings for the two spatial axes."""
    y, x = torch.meshgrid(torch.arange(7), torch.arange(7), indexing="ij")
    frequencies = 10000 ** (-torch.arange(D_MODEL // 4) / (D_MODEL // 4))
    horizontal = x.flatten()[:, None] * frequencies
    vertical = y.flatten()[:, None] * frequencies
    return torch.cat((horizontal.sin(), horizontal.cos(), vertical.sin(), vertical.cos()), dim=-1)


def encoder(layers):
    layer = nn.TransformerEncoderLayer(D_MODEL, N_HEADS, DIM_FF, activation="gelu",
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(D_MODEL), enable_nested_tensor=False)


class VisualStudent(nn.Module):
    def __init__(self, weights: ResNet18_Weights | None = None):
        super().__init__()
        backbone = resnet18(weights=weights)
        self.early = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
                                   backbone.layer1, backbone.layer2).requires_grad_(False)
        self.late = nn.Sequential(backbone.layer3, backbone.layer4)
        self.visual_proj = nn.Conv2d(512, D_MODEL, 1)
        self.register_buffer("spatial_position", spatial_position())
        self.views = nn.Embedding(2, D_MODEL)
        self.state_proj = nn.Linear(20, D_MODEL)
        self.ages = nn.Embedding(HISTORY, D_MODEL)

        self.cls = nn.Embedding(1, D_MODEL)
        self.action_proj = nn.Linear(7, D_MODEL)
        self.action_steps = nn.Embedding(HORIZON, D_MODEL)
        self.posterior = encoder(VAE_LAYERS)
        self.posterior_stats = nn.Linear(D_MODEL, LATENT_DIM * 2)
        self.latent_proj = nn.Linear(LATENT_DIM, D_MODEL)

        self.policy_encoder = encoder(ENC_LAYERS)
        layer = nn.TransformerDecoderLayer(D_MODEL, N_HEADS, DIM_FF, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.policy_decoder = nn.TransformerDecoder(layer, DEC_LAYERS, norm=nn.LayerNorm(D_MODEL))
        self.queries = nn.Embedding(HORIZON, D_MODEL)
        self.action_head = nn.Linear(D_MODEL, 7)

        self.register_buffer("rgb_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_scale", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.register_buffer("state_mean", torch.zeros(20))
        self.register_buffer("state_scale", torch.ones(20))
        self.register_buffer("delta_mean", torch.zeros(HORIZON, 6))
        self.register_buffer("delta_scale", torch.ones(HORIZON, 6))
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.early.eval()
        for module in self.late.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    @staticmethod
    def augment(x):
        brightness, contrast = x.new_empty((2, len(x), 1, 1, 1)).uniform_(.9, 1.1)
        color_gain = x.new_empty((len(x), 3, 1, 1)).uniform_(.92, 1.08)
        x.mul_(brightness * color_gain)
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        return x.sub_(mean).mul_(contrast).add_(mean).clamp_(0., 1.)

    def forward(self, images, state_hist, actions=None, action_is_pad=None):
        batch_size = images.shape[0]
        pixels = images.flatten(0, 1).permute(0, 3, 1, 2).to(torch.float32).div_(255.)
        if self.training:
            pixels = self.augment(pixels)
        pixels.sub_(self.rgb_mean).div_(self.rgb_scale)
        visual = self.visual_proj(self.late(self.early(pixels))).flatten(2).transpose(1, 2)
        visual = visual.reshape(batch_size, 2, 49, D_MODEL)
        visual = visual + self.spatial_position + self.views.weight[:, None, :]
        proprio = self.state_proj((state_hist - self.state_mean) / self.state_scale) + self.ages.weight

        if self.training:
            action_tokens = self.action_proj(actions) + self.action_steps.weight
            cls = self.cls.weight.expand(batch_size, 1, D_MODEL)
            prefix_pad = action_is_pad.new_zeros((batch_size, 1 + HISTORY))
            tokens = torch.cat((cls, proprio, action_tokens), dim=1)
            pad = torch.cat((prefix_pad, action_is_pad), dim=1)
            posterior = self.posterior(tokens, src_key_padding_mask=pad)[:, 0]
            mu, logvar = self.posterior_stats(posterior).float().chunk(2, dim=-1)
            z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        else:
            z = proprio.new_zeros((batch_size, LATENT_DIM))

        memory = self.policy_encoder(torch.cat(
            (self.latent_proj(z)[:, None], proprio, visual.flatten(1, 2)), dim=1))
        queries = self.queries.weight.expand(batch_size, HORIZON, D_MODEL)
        prediction = self.action_head(self.policy_decoder(queries, memory))
        if self.training:
            return prediction, mu, logvar
        return prediction

    def command(self, prediction, current_state):
        delta = prediction[..., :6].float() * self.delta_scale + self.delta_mean
        return torch.cat((current_state[..., None, :6] + delta,
                          prediction[..., 6:].float().sigmoid()), dim=-1)


def append_state(history, state):
    if history:
        history.append(state)
    else:
        history.extend([state] * HISTORY)
    return np.stack(history)


@torch.inference_mode()
def predict_chunk(model, device, pixels, history):
    images = torch.from_numpy(pixels).to(device)
    state_hist = torch.from_numpy(history).to(device=device, dtype=torch.float32)
    return model.command(model(images, state_hist), state_hist[:, -1]).cpu().numpy()


class StudentSession:
    def __init__(self, model, device, exec_horizon=EXEC_HORIZON):
        if not 1 <= exec_horizon <= HORIZON:
            raise ValueError(f"exec_horizon must be in [1, {HORIZON}]")
        self.model = model
        self.device = device
        self.exec_horizon = exec_horizon
        self.history = deque(maxlen=HISTORY)

    def __call__(self, state, wrist, ego):
        history = append_state(self.history, state)
        pixels = resize_views(wrist[None], ego[None])
        return predict_chunk(self.model, self.device, pixels, history[None])[0, :self.exec_horizon]


def load_student(path, device):
    model = VisualStudent()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["weights"])
    return model.to(device=device, memory_format=torch.channels_last).eval()
