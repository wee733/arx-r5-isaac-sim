"""Training-side contracts. Run the model tests in the pinned GR00T environment."""

import json
from pathlib import Path

import pytest

from training.common.mixer import load_mixture


def fixture_dataset(root, split, name):
    meta = root / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "splits": {"train": "0:1"},
                "fps": 30,
                "features": {"action": {"shape": [7]}},
                "total_episodes": 1,
            }
        )
    )
    (meta / "audit.json").write_text(
        json.dumps(
            {
                "split": split,
                "accepted": 1,
                "clips": 1,
                "episodes": [{"source_sha256": name, "frames": 8, "source_interval": [0, 8]}],
            }
        )
    )
    (meta / "modality.json").write_text("{}")


def test_mixture_rejects_held_out_and_duplicate_roots(tmp_path):
    path = tmp_path / "mix.json"
    entry = {"path": "one", "weight": 1.0, "domain": "sim"}
    fixture_dataset(tmp_path / "one", "sealed", "x")
    path.write_text(json.dumps({"datasets": [entry]}))
    with pytest.raises(ValueError, match="training-only"):
        load_mixture(path)
    fixture_dataset(tmp_path / "two", "training", "y")
    path.write_text(json.dumps({"datasets": [{**entry, "path": "two"}] * 2}))
    with pytest.raises(ValueError, match="repeated"):
        load_mixture(path)


def test_weights_for_sim_real_and_recovery(tmp_path):
    entries = []
    for domain, weight in (("sim", 0.6), ("real", 0.3), ("dagger", 0.1)):
        fixture_dataset(tmp_path / domain, "training", domain)
        entries.append({"path": domain, "weight": weight, "domain": domain})
    path = tmp_path / "mix.json"
    path.write_text(json.dumps({"datasets": entries}))
    assert [d["mix_ratio"] for d in load_mixture(path)] == [0.6, 0.3, 0.1]


def test_supervised_clips_and_source_isolation(tmp_path):
    root = tmp_path / "one"
    fixture_dataset(root, "training", "same-trajectory")
    meta = root / "meta"
    audit = json.loads((meta / "audit.json").read_text())
    clip = audit["episodes"][0]
    audit.update(
        clips=2, episodes=[dict(clip, source_interval=[0, 2]), dict(clip, source_interval=[5, 8])]
    )
    (meta / "audit.json").write_text(json.dumps(audit))
    info = json.loads((meta / "info.json").read_text())
    (meta / "info.json").write_text(json.dumps(dict(info, total_episodes=2)))
    mix = tmp_path / "mix.json"
    sim = {"path": "one", "domain": "sim", "weight": 1}
    mix.write_text(json.dumps({"datasets": [sim]}))
    assert len(load_mixture(mix)) == 1
    fixture_dataset(tmp_path / "real", "training", "same-trajectory")
    mix.write_text(json.dumps({"datasets": [sim, dict(sim, path="real", domain="real")]}))
    with pytest.raises(ValueError, match="repeats across"):
        load_mixture(mix)
    mix.write_text(json.dumps({"datasets": [sim]}))
    audit["episodes"][1]["source_interval"] = [1, 7]
    (meta / "audit.json").write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="overlapping"):
        load_mixture(mix)


@pytest.mark.parametrize("mode", ["full", "frozen_vlm", "lora"])
def test_language_adapter_gradient_and_merged_inference(tmp_path, mode):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("gr00t")
    from safetensors.torch import load_file, save_file
    from training.groot_n17.export import export
    from training.groot_n17.pipeline import configure_model, DoorTrainingConfig

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Module()
            self.backbone.model = torch.nn.Module()
            self.backbone.model.language_model = torch.nn.ModuleDict(
                {"q_proj": torch.nn.Linear(4, 4)}
            )
            self.action_head = torch.nn.Linear(4, 2)

        def forward(self, x):
            return self.action_head(self.backbone.model.language_model["q_proj"](x))

    model = Toy()
    cfg = DoorTrainingConfig(training_mode=mode, lora_rank=2, lora_alpha=4)
    counts = configure_model(model, cfg)
    assert (counts["adapter"] > 0) == (mode == "lora")
    x = torch.arange(4, dtype=torch.float32)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.05)
    model(x).sum().backward()
    optimizer.step()
    (tmp_path / "experiment_cfg").mkdir()
    (tmp_path / "processor").mkdir()
    (tmp_path / "experiment_cfg/door_training.json").write_text(
        json.dumps({"mode": mode, "lora_rank": 2, "lora_alpha": 4})
    )
    for name in ("processor_config.json", "embodiment_id.json", "statistics.json"):
        (tmp_path / "processor" / name).write_text("{}")
    (tmp_path / "config.json").write_text("{}")
    save_file(model.state_dict(), tmp_path / "model.safetensors")
    export(tmp_path, tmp_path / "inference")
    base = Toy()
    base.load_state_dict(load_file(tmp_path / "inference/model.safetensors"), strict=True)
    torch.testing.assert_close(base(x), model(x), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("offsets", [[0], [-1, 0]])
def test_checkpoint_observation_shapes_and_camera_order(offsets):
    pytest.importorskip("gr00t")
    from gr00t.data.utils import parse_modality_configs
    from door_stack.policy.groot import observation, validate_modalities
    import numpy as np

    cfg = json.loads(Path("models/groot-n17-b2arx-door/processor_config.json").read_text())
    raw = cfg["processor_kwargs"]["modality_configs"]
    raw["new_embodiment"]["video"]["delta_indices"] = offsets
    modalities = parse_modality_configs(raw)["new_embodiment"]
    validate_modalities(modalities, 16)
    state = np.arange(13, dtype=np.float32)
    wrist = np.arange(2 * 3 * 2 * 3, dtype=np.uint8).reshape(2, 3, 2, 3)
    obs = {"state": state, "wrist": wrist, "ego": 255 - wrist}
    parsed = observation(obs, modalities)
    for camera in ("wrist", "ego"):
        np.testing.assert_array_equal(parsed["video"][camera], obs[camera][None, -len(offsets) :])
    np.testing.assert_array_equal(parsed["state"]["eef"], state[None, None, :6])
    assert parsed["state"]["joints"].shape == (1, 1, 6)
    assert parsed["state"]["gripper"].shape == (1, 1, 1)
    if len(offsets) == 2:
        with pytest.raises(ValueError, match="missing video"):
            observation(dict(obs, wrist=wrist[-1:]), modalities)
    from gr00t.data.types import ActionRepresentation

    modalities["action"].action_configs[0].rep = ActionRepresentation.DELTA
    with pytest.raises(ValueError, match="action semantics"):
        validate_modalities(modalities, 16)
    modalities["video"].delta_indices = [-2, -1, 0]
    with pytest.raises(ValueError, match="history"):
        validate_modalities(modalities, 16)


def test_gr00t_training_history_starts_at_the_first_frame(tmp_path, monkeypatch):
    pytest.importorskip("gr00t")
    import sys
    import numpy as np
    import pandas as pd
    import yaml
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import ModalityConfig
    from training.groot_n17.train import main

    monkeypatch.chdir(tmp_path)
    for model in (Path("base"), Path("nvidia/Cosmos-Reason2-2B")):
        model.mkdir(parents=True)
        (model / "config.json").write_text("{}")
    fixture_dataset(Path("training-input"), "training", "raw-source")
    Path("mix.json").write_text(
        json.dumps({"datasets": [{"domain": "sim", "path": "training-input", "weight": 1}]})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--mode",
            "frozen_vlm",
            "--mix",
            "mix.json",
            "--base",
            "base",
            "--backbone",
            "nvidia/Cosmos-Reason2-2B",
            "--video-history",
            "2",
            "--config-only",
            "--output",
            "cfg.yaml",
        ],
    )
    main()
    data = yaml.safe_load(Path("cfg.yaml").read_text())["data"]
    raw = data["modality_configs"]["new_embodiment"]
    mods = {"video": ModalityConfig(**raw["video"]), "language": ModalityConfig(**raw["language"])}
    df = pd.DataFrame(
        {
            "video.ego": [np.array([i]) for i in range(3)],
            "video.wrist": [np.array([10 + i]) for i in range(3)],
            "language.annotation.human.task_description": ["open"] * 3,
        }
    )
    step = extract_step_data(
        df, 0, mods, EmbodimentTag.NEW_EMBODIMENT, allow_padding=data["allow_padding"]
    )
    assert [pixel.item() for pixel in step.images["ego"]] == [0, 0]
    assert [pixel.item() for pixel in step.images["wrist"]] == [10, 10]


def test_gr00t_native_pose_flow_and_binary_gripper(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("gr00t")
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
    from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
    from transformers.feature_extraction_utils import BatchFeature
    from training.groot_n17 import GRIPPER_HEAD, GRIPPER_WEIGHTS
    from training.groot_n17.binary_gripper import BinaryDoorHead
    from training.groot_n17.export import export
    from safetensors.torch import load_file, save_file

    cfg = Gr00tN1d7Config(
        backbone_embedding_dim=16, input_embedding_dim=16, hidden_size=16,
        action_horizon=4, max_action_dim=8, max_state_dim=16, max_num_embodiments=1,
        num_inference_timesteps=1, use_alternate_vl_dit=False, max_seq_len=8, state_dropout_prob=0.2,
        diffusion_model_cfg=dict(num_layers=1, num_attention_heads=2, attention_head_dim=8,
                                 dropout=0.0, output_dim=16, norm_type="ada_norm",
                                 positional_embeddings=None, interleave_self_attention=False))
    torch.manual_seed(23)
    head = BinaryDoorHead(Gr00tN1d7ActionHead(cfg))
    assert head.flow.state_dropout_prob == 0 and cfg.state_dropout_prob == 0.2
    inputs = BatchFeature(data=dict(action=torch.randn(2, 4, 8), state=torch.randn(2, 1, 16),
                                    embodiment_id=torch.zeros(2, dtype=torch.long),
                                    action_mask=torch.ones(2, 4, 8)))
    inputs.action[:, :, 6] = torch.tensor([-1., -1., 1., 1.])
    inputs.action_mask[:, 3] = 0
    inputs.action_mask[:, :, 7] = 0
    backbone = BatchFeature(data=dict(backbone_features=torch.randn(2, 3, 16),
                                      backbone_attention_mask=torch.tensor([[1, 1, 0], [1, 1, 1]])))
    out = head(BatchFeature(data=dict(backbone)), inputs)
    assert out["action_loss"][:, :, 6].count_nonzero() == 0
    assert out["gripper_bce"].item() > 0
    out["loss"].backward()
    assert head.classifier[-1].weight.grad.norm() > 0
    head.eval()
    with torch.inference_mode():
        observation = BatchFeature(data=dict(state=inputs.state, embodiment_id=inputs.embodiment_id))
        logits = head.get_action(BatchFeature(data=dict(backbone)), observation)["action_pred"][..., 6]
        assert set(logits.flatten().tolist()) <= {-1.0, 1.0}
    (tmp_path / "experiment_cfg").mkdir()
    (tmp_path / "processor").mkdir()
    audit = dict(mode="full", lora_rank=16, lora_alpha=32, gripper_head=GRIPPER_HEAD)
    (tmp_path / "experiment_cfg/door_training.json").write_text(json.dumps(audit))
    for name in ("processor_config.json", "embodiment_id.json", "statistics.json"):
        (tmp_path / "processor" / name).write_text("{}")
    (tmp_path / "config.json").write_text("{}")
    save_file({"action_head." + k: v for k, v in head.state_dict().items()},
              tmp_path / "model.safetensors")
    dest = tmp_path / "inference"
    export(tmp_path, dest)
    standard = torch.nn.Module()
    standard.action_head = Gr00tN1d7ActionHead(cfg)
    standard.load_state_dict(load_file(dest / "model.safetensors"), strict=True)
    restored = BinaryDoorHead(standard.action_head)
    restored.classifier.load_state_dict(load_file(dest / GRIPPER_WEIGHTS), strict=True)
    for key, value in head.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value)


def test_gr00t_binary_normalization_rejects_continuous_or_missing_bounds():
    pytest.importorskip("gr00t")
    import numpy as np
    from types import SimpleNamespace
    from training.groot_n17.binary_gripper import validate_gripper_normalization

    bounds = {"min": [0], "max": [np.float32(.028)]}
    processor = SimpleNamespace(state_action_processor=SimpleNamespace(
        norm_params={"new_embodiment": {"action": {"gripper": bounds}}}))
    validate_gripper_normalization(processor)
    bounds["max"] = [np.nan]
    with pytest.raises(ValueError, match="normalization"):
        validate_gripper_normalization(processor)
    del bounds["max"]
    with pytest.raises(KeyError):
        validate_gripper_normalization(processor)
