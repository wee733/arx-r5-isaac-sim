"""Adapter for the official GR00T N1.7 checkpoint/processor."""

import numpy as np


def load(checkpoint, horizon):
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.utils import parse_observation_gr00t

    policy = Gr00tPolicy(
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT, model_path=str(checkpoint), device="cuda"
    )
    modalities = policy.get_modality_config()
    offsets = modalities["video"].delta_indices

    def predict(obs):
        state = obs["state"]
        if len(offsets) > obs["wrist"].shape[0]:
            raise ValueError("missing video history required by checkpoint")
        values = {
            "annotation.human.task_description": "Unlock and open the door while holding the knob.",
            "state.eef": state[None, :6],
            "state.gripper": state[None, 6:7],
            "state.joints": state[None, 7:],
        }
        for key in ("wrist", "ego"):
            values[f"video.{key}"] = obs[key][np.asarray(offsets) + len(obs[key]) - 1]
        result, _ = policy.get_action(parse_observation_gr00t(values, modalities))
        return np.concatenate((result["eef"][0], result["gripper"][0]), axis=1)

    return predict
