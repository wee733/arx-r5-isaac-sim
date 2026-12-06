import cv2
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACT

HORIZON = 16
VIEWS = ("wrist", "ego")


def network(pretrained):
    camera = PolicyFeature(FeatureType.VISUAL, (3, 224, 224))
    cfg = ACTConfig(input_features={"observation.state": PolicyFeature(FeatureType.STATE, (20,)),
                                    **{"observation.images." + k: camera for k in VIEWS}},
                    output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
                    vision_backbone="resnet18", pretrained_backbone_weights=pretrained,
                    chunk_size=HORIZON, n_action_steps=1, dim_model=128, dim_feedforward=512, n_heads=4,
                    n_encoder_layers=2, n_decoder_layers=1, n_vae_encoder_layers=2, latent_dim=16,
                    temporal_ensemble_coeff=.01, kl_weight=1., device="cuda")
    model = ACT(cfg)
    for name, stage in model.backbone.named_children():
        stage.requires_grad_(name in ("layer3", "layer4"))
    return model.cuda()


def resize(view):
    return cv2.resize(view, (224, 224), interpolation=cv2.INTER_AREA)


def visual_batch(pixels):
    x = pixels.permute(0, 3, 1, 2).float() / 255.
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return (x-mean)/std


def predictor(checkpoint):
    saved = torch.load(checkpoint, weights_only=True, map_location="cuda")
    model = network(None).eval()
    model.load_state_dict(saved["weights"])

    @torch.inference_mode()
    def infer(state, wrist, ego):
        images = [visual_batch(torch.from_numpy(resize(p)).cuda()[None]) for p in (wrist, ego)]
        proprio = torch.from_numpy(state).cuda()[None]
        batch = {"observation.images": images, "observation.state": (proprio-saved["state_mean"])/saved["state_scale"]}
        chunk = model(batch)[0][0]
        delta = chunk[:, :6]*saved["delta_scale"] + saved["delta_mean"]
        joints = proprio[:, :6] + delta
        return torch.cat([joints, chunk[:, 6:].sigmoid()], dim=-1).cpu().numpy()

    return infer
