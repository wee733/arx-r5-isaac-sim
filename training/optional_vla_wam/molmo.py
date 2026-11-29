"""Run the native LeRobot MolmoAct2 trainer and serve a saved checkpoint through PolicyRPC."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from door_stack.data.task import TASK

LEROBOT_REVISION = "712d75a8ae62b1ddb9219992ad10c118241eb13a"
CAMERAS = ("wrist", "ego")
CONTROL_MODE = "absolute end effector position and rotation vector in the robot mount frame, absolute finger position"


def load(checkpoint, horizon):
    """Load the native processor and return absolute XYZ/rotvec/finger actions."""
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy

    policy = MolmoAct2Policy.from_pretrained(str(checkpoint)).to("cuda").eval()
    if policy.config.chunk_size != horizon or policy.config.control_mode != CONTROL_MODE:
        raise ValueError(
            "MolmoAct2 horizon or control frame differs from the requested rollout contract"
        )
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(checkpoint))

    @torch.inference_mode()
    def predict(obs):
        batch = {"observation.state": torch.from_numpy(obs["state"])[None], "task": [TASK]}
        for camera in CAMERAS:
            image = torch.from_numpy(obs[camera][-1]).permute(2, 0, 1).float().div(255)
            batch[f"observation.images.{camera}"] = image[None]
        return post(policy.predict_action_chunk(pre(batch)))[0].float().cpu().numpy()

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "stations", "canary-report", "weights", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--gpus", type=int, default=2)
    args = parser.parse_args()
    from door_stack.eval.release import check

    receipt = check(args.dataset, args.stations, args.canary_report)
    if min(args.steps, args.gpus, args.horizon) <= 0:
        parser.error("positive GPU count, horizon and step budget are required")
    weights = args.weights.resolve(strict=True)
    if not (weights / "config.json").is_file():
        parser.error("--weights must be a local released MolmoAct2 checkpoint")
    import lerobot
    from lerobot.scripts.convert_dataset_v21_to_v30 import convert_dataset

    commit = subprocess.check_output(
        ["git", "-C", str(Path(lerobot.__file__).parent), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != LEROBOT_REVISION:
        raise ValueError(
            f"expected the reviewed LeRobot revision {LEROBOT_REVISION}, found {commit}"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    dataset = args.output.resolve() / "dataset"
    (args.output / "release.json").write_text(json.dumps(receipt, indent=2))
    # The official converter works in place and renames its input. Use an independent copy.
    shutil.copytree(args.dataset, dataset)
    convert_dataset(
        repo_id="local/arx-door", root=dataset, push_to_hub=False, force_conversion=True
    )
    command = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--num_processes",
        str(args.gpus),
        "--mixed_precision=bf16",
        "-m",
        "lerobot.scripts.lerobot_train",
        "--dataset.repo_id=local/arx-door",
        f"--dataset.root={dataset}",
        "--dataset.video_backend=pyav",
        "--policy.type=molmoact2",
        f"--policy.checkpoint_path={weights}",
        "--policy.device=cuda",
        "--policy.action_mode=continuous",
        "--policy.train_mode_vlm=fft",
        "--policy.freeze_embedding=false",
        f"--policy.chunk_size={args.horizon}",
        f"--policy.n_action_steps={args.horizon}",
        f"--policy.image_keys={json.dumps(['observation.images.' + k for k in CAMERAS])}",
        "--policy.setup_type=ARX robot arm opening a knob door",
        f"--policy.control_mode={CONTROL_MODE}",
        '--policy.normalization_mapping={"ACTION":"MEAN_STD","STATE":"MEAN_STD","VISUAL":"IDENTITY"}',
        "--policy.push_to_hub=false",
        f"--steps={args.steps}",
        f"--output_dir={args.output.resolve() / 'model'}",
    ]
    (args.output / "command.json").write_text(json.dumps(command, indent=2))
    subprocess.run(
        command, check=True, env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    )


if __name__ == "__main__":
    main()
