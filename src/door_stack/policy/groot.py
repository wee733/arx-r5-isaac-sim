"""Adapt the official N1.7 processor's batched observation and action format to PolicyRPC."""

import numpy as np

from training.groot_n17 import GRIPPER_HEAD, GRIPPER_WEIGHTS


def action_contract():
    from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType

    return {
        "eef": ActionConfig(
            ActionRepresentation.RELATIVE, ActionType.EEF, ActionFormat.XYZ_ROTVEC, "eef"
        ),
        "gripper": ActionConfig(
            ActionRepresentation.ABSOLUTE, ActionType.NON_EEF, ActionFormat.DEFAULT, "gripper"
        ),
    }


def validate_modalities(modalities, horizon):
    offsets = list(modalities["video"].delta_indices)
    if offsets not in ([0], [-1, 0]):
        raise ValueError(f"unsupported GR00T camera history {offsets}")
    expected = {
        "video": {"ego", "wrist"},
        "state": {"eef", "gripper", "joints"},
        "action": {"eef", "gripper"},
        "language": {"annotation.human.task_description"},
    }
    for name, keys in expected.items():
        if set(modalities[name].modality_keys) != keys:
            raise ValueError(f"checkpoint {name} keys differ from the door contract")
    if list(modalities["state"].delta_indices) != [0] or list(
        modalities["action"].delta_indices
    ) != list(range(horizon)):
        raise ValueError("checkpoint state timing or action horizon differs from PolicyRPC")
    action = modalities["action"]
    if (
        action.action_configs is None
        or dict(zip(action.modality_keys, action.action_configs, strict=True)) != action_contract()
    ):
        raise ValueError(
            "checkpoint action semantics differ from mount-frame EEF and absolute gripper"
        )


def observation(obs, modalities):
    from gr00t.data.utils import parse_observation_gr00t
    from door_stack.data.task import TASK

    offsets = np.asarray(modalities["video"].delta_indices)
    state = obs["state"]
    values = {
        "annotation.human.task_description": TASK,
        "state.eef": state[None, :6],
        "state.gripper": state[None, 6:7],
        "state.joints": state[None, 7:],
    }
    for key in ("wrist", "ego"):
        frames = obs[key]
        if len(frames) < len(offsets):
            raise ValueError("missing video history required by checkpoint")
        values[f"video.{key}"] = frames[offsets + len(frames) - 1]
    return parse_observation_gr00t(values, modalities)


def load(checkpoint, horizon, *, binary=False):
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    if not binary and (checkpoint / GRIPPER_WEIGHTS).is_file():
        raise ValueError("select groot-binary for a categorical gripper checkpoint")
    policy = Gr00tPolicy(
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT, model_path=str(checkpoint), device="cuda"
    )
    if binary:
        import json
        from safetensors.torch import load_file
        from training.groot_n17.binary_gripper import BinaryDoorHead, validate_gripper_normalization

        if json.loads((checkpoint / "door_training.json").read_text())["gripper_head"] != GRIPPER_HEAD:
            raise ValueError("expected the qualified GR00T categorical gripper checkpoint")
        validate_gripper_normalization(policy.processor)
        head = BinaryDoorHead(policy.model.action_head)
        head.classifier.load_state_dict(load_file(checkpoint / GRIPPER_WEIGHTS), strict=True)
        head.classifier.to(next(head.flow.parameters()))
        policy.model.action_head = head.eval()
    modalities = policy.get_modality_config()
    validate_modalities(modalities, horizon)

    def predict(obs):
        result, _ = policy.get_action(observation(obs, modalities))
        return np.concatenate((result["eef"][0], result["gripper"][0]), axis=1)

    return predict


def load_binary(checkpoint, horizon):
    return load(checkpoint, horizon, binary=True)
