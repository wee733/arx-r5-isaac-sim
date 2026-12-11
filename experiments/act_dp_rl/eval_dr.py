"""Evaluate a PolicyRPC strategy on the ten frozen physical and visual DR trials."""
import argparse
from pathlib import Path

from door_sim.eval.eval_rollout import run_episode as _run_episode, run_trials
from .dr import UNSEEN_PATH, load_trials, physics_for_trial, reset_dr_batch


def _reset_dr_trial(cell, trial):
    reset_dr_batch(
        cell, [trial["panel_look"]], [trial["knob_finish"]],
        trial["light_intensity_scale"], trial["light_color_rgb"],
        trial["light_elevation_deg"], trial["light_azimuth_deg"],
        trial["seed"], [trial["station"]], [physics_for_trial(trial, randomize=True)],
    )


def run_episode(cell, trial, socket_path, action_space, stem):
    return _run_episode(cell, trial, socket_path, action_space, stem,
                        reset_cell=_reset_dr_trial, extra=dict(trial=trial))


def run(output, socket_path, action_space, trials):
    from .dagger_scene import RandomizedWorkcell

    output.mkdir(parents=True, exist_ok=False)
    cell = RandomizedWorkcell(1, 201)
    run_trials(cell, trials, output, socket_path, action_space,
               reset_cell=_reset_dr_trial, extra_fn=lambda trial: dict(trial=trial))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--action-space", choices=("joint_pos", "eef_pose"), default="joint_pos")
    parser.add_argument("--trials", type=Path, default=UNSEEN_PATH)
    args = parser.parse_args()
    trials = load_trials(args.trials, randomize=True)

    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=True, device="cpu").app
    try:
        run(args.output, args.socket, args.action_space, trials)
    finally:
        app.close()


if __name__ == "__main__":
    main()
