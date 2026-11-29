"""Train the N1.7 frozen, LoRA or full comparison using the official experiment runner."""

import argparse
from pathlib import Path

from training.common.mixer import load_mixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mix", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["frozen_vlm", "lora", "full"], required=True)
    parser.add_argument("--video-history", type=int, choices=[1, 2], default=2)
    parser.add_argument("--state-dropout", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--global-batch", type=int, default=8)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--config-only", action="store_true")
    args = parser.parse_args()
    if (
        not 0 <= args.state_dropout <= 1
        or min(args.gpus, args.steps, args.global_batch, args.accumulation, args.video_history)
        <= 0
    ):
        parser.error(
            "positive training budget/history and a dropout probability in [0,1] are required"
        )
    if not 1 <= args.horizon <= 40 or args.global_batch % args.gpus:
        parser.error("horizon must fit N1.7; global batch must be divisible by GPUs")
    if not (args.base / "config.json").is_file() or not (args.backbone / "config.json").is_file():
        parser.error("base and backbone must be local Transformers snapshots")
    if Path("nvidia/Cosmos-Reason2-2B").resolve() != args.backbone.resolve():
        parser.error(
            "run from a directory containing nvidia/Cosmos-Reason2-2B linked to --backbone"
        )
    from gr00t.configs.base_config import get_default_config
    from gr00t.configs.data.embodiment_configs import register_modality_config
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import ModalityConfig
    from door_stack.policy.groot import action_contract
    from training.groot_n17.pipeline import DoorTrainingConfig

    tag = EmbodimentTag.NEW_EMBODIMENT
    actions = action_contract()
    register_modality_config(
        {
            "video": ModalityConfig(
                delta_indices=list(range(1 - args.video_history, 1)),
                modality_keys=["wrist", "ego"],
            ),
            "state": ModalityConfig(delta_indices=[0], modality_keys=["eef", "gripper", "joints"]),
            "action": ModalityConfig(
                delta_indices=list(range(args.horizon)),
                modality_keys=list(actions),
                action_configs=list(actions.values()),
            ),
            "language": ModalityConfig(
                delta_indices=[0], modality_keys=["annotation.human.task_description"]
            ),
        },
        tag,
    )
    cfg = get_default_config().load_dict({"data": {"datasets": load_mixture(args.mix)}})
    cfg.model = DoorTrainingConfig(
        training_mode=args.mode,
        model_name="nvidia/Cosmos-Reason2-2B",
        tune_visual=args.mode == "full",
        tune_llm=args.mode != "frozen_vlm",
        tune_projector=True,
        tune_diffusion_model=True,
        tune_vlln=True,
        use_relative_action=True,
        state_dropout_prob=args.state_dropout,
    )
    cfg.training.start_from_checkpoint = str(args.base.absolute())
    cfg.training.transformers_local_files_only = True
    cfg.training.output_dir = str(args.output)
    cfg.training.experiment_name = None
    cfg.training.num_gpus = args.gpus
    cfg.training.global_batch_size = args.global_batch
    cfg.training.gradient_accumulation_steps = args.accumulation
    cfg.training.max_steps = args.steps
    cfg.training.save_steps = min(200, args.steps)
    cfg.training.save_total_limit = 1
    cfg.training.save_only_model = True
    cfg.training.learning_rate = 2e-5
    cfg.training.gradient_checkpointing = True
    cfg.training.use_wandb = False
    cfg.training.dataloader_num_workers = 2
    cfg.training.optim = "adamw_torch"
    cfg.data.ds_weights_alpha = None
    # The native loader otherwise selects iloc[-1] at the first two-frame observation.
    cfg.data.allow_padding = True
    cfg.validate()
    if args.config_only:
        cfg.save(args.output)
        return
    from gr00t.experiment.experiment import run

    run(cfg)


if __name__ == "__main__":
    main()
