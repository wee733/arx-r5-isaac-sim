"""A distinct NVIDIA-registered pipeline adds PEFT to the language projections."""

from dataclasses import dataclass
from pathlib import Path
import json

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline
from gr00t.model.registry import register_model
from gr00t.utils.dist_utils import run_on_rank0
from peft import LoraConfig, inject_adapter_in_model

from . import GRIPPER_HEAD
from .binary_gripper import BinaryDoorHead, validate_gripper_normalization


@dataclass
class DoorTrainingConfig(Gr00tN1d7Config):
    training_mode: str = "frozen_vlm"
    lora_rank: int = 16
    lora_alpha: int = 32


def configure_model(model, config):
    mode = config.training_mode
    if mode != "full":
        model.backbone.requires_grad_(False)
    if mode == "lora":
        adapter = LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
            lora_dropout=0,
        )
        inject_adapter_in_model(adapter, model.backbone.model.language_model)
    counts = {"backbone": 0, "adapter": 0, "action_head": 0}
    for name, param in model.named_parameters():
        is_adapter = ".lora_" in name
        backbone = name.startswith("backbone.")
        expected = mode == "full" or is_adapter or not backbone
        if bool(param.requires_grad) != expected:
            raise RuntimeError(f"inconsistent {mode} trainability for {name}")
        if expected:
            counts["adapter" if is_adapter else "backbone" if backbone else "action_head"] += (
                param.numel()
            )
    if counts["action_head"] <= 0 or (mode == "lora" and counts["adapter"] <= 0):
        raise RuntimeError(f"empty trainable group: {counts}")
    return counts


class DoorTrainingPipeline(Gr00tN1d7Pipeline):
    def setup(self):
        super().setup()
        validate_gripper_normalization(self.processor)
        self.model.action_head = BinaryDoorHead(self.model.action_head)
        counts = configure_model(self.model, self.model_config)
        audit = {
            "mode": self.model_config.training_mode,
            "gripper_head": GRIPPER_HEAD,
            "trainable_parameters": counts,
            "lora_rank": self.model_config.lora_rank,
            "lora_alpha": self.model_config.lora_alpha,
            "processor_state_dropout": self.processor.state_dropout_prob,
            "encoded_state_dropout": self.model.action_head.flow.state_dropout_prob,
        }
        path = Path(self.save_cfg_dir) / "door_training.json"
        run_on_rank0(path.write_text, json.dumps(audit, indent=2), label="door_training.json")


register_model(DoorTrainingConfig, DoorTrainingPipeline)
