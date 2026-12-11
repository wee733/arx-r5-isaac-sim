"""Evaluate a PolicyRPC strategy on the ten frozen physical and visual DR trials."""
import argparse
import csv
from pathlib import Path
from time import monotonic

import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation

from door_sim.datagen.recording import write_json
from door_sim.eval.ensemble import TemporalEnsemble
from door_sim.eval.score import FIELDS, score
from door_sim.rpc.policy import Client
from .dr import UNSEEN_PATH, load_trials, physics_for_trial

PHASES = ("reached_knob", "grasped_knob", "unlocked_latch", "opened_door")


def run_episode(cell, trial, socket_path, action_space, stem):
    seed, station = trial["seed"], trial["station"]
    cell.variants([trial["panel_look"]], [trial["knob_finish"]])
    cell.lighting(trial["light_intensity_scale"], trial["light_color_rgb"],
                  trial["light_elevation_deg"], trial["light_azimuth_deg"])
    cell.reset(seed, np.asarray([station]))
    cell.reset_physics([physics_for_trial(trial, randomize=True)])
    initial_q = cell.q()[0].tolist()
    ensemble = TemporalEnsemble()
    physical = []
    video_frames = 0
    abort_stage = ""
    abort_error = ""
    client = Client(socket_path, action_space)
    try:
        with (imageio.get_writer(stem.with_suffix(".mp4"), fps=30, codec="libx264",
                                 macro_block_size=1, ffmpeg_log_level="error") as video,
              stem.with_suffix(".csv").open("x") as stream):
            writer = csv.writer(stream)
            writer.writerow(["physics_tick", *FIELDS, *[f"pre_q_meas_{i+1}" for i in range(7)],
                             *[f"issued_joint_{i+1}" for i in range(7)]])
            for _ in range(360):
                try:
                    obs = cell.observe()
                    video.append_data(np.concatenate((obs["wrist_rgb"][0], obs["ego_rgb"][0]), axis=1))
                    video_frames += 1
                    action = ensemble.action(client.infer(monotonic(), obs))
                    if action_space == "eef_pose":
                        ik = np.r_[action[:3], Rotation.from_rotvec(action[3:6]).as_quat(), action[6]]
                        joint = cell.ik(ik[None])
                    else:
                        joint = action[None]
                    trace = cell.step(joint)[0]
                except FloatingPointError as error:
                    abort_stage, abort_error = "nonfinite", str(error)
                    break
                except (EOFError, ConnectionError) as error:
                    abort_stage, abort_error = "rpc_disconnect", str(error)
                    break
                writer.writerows((len(physical) + k + 1, *sample, *obs["q_meas"][0], *cell.last[0])
                                 for k, sample in enumerate(trace))
                physical.extend(trace)
                if np.abs(trace[:, 7:]).max() > 5. or score(physical)["opened_door"]:
                    break
            if not abort_stage:
                wrist, ego = cell.images()
                video.append_data(np.concatenate((wrist[0], ego[0]), axis=1))
                video_frames += 1
    finally:
        if abort_stage:
            client.conn.close()
        else:
            client.close()
    result = score(physical) if physical else {
        **dict.fromkeys(PHASES, False), "peak_joint_vel_rad_s": None, "max_arm_collision_n": None,
    }
    if abort_stage:
        result.update(failure_stage=abort_stage, error=abort_error, opened_door=False)
    result.update(reset_seed=seed, frames=len(physical)//4, video_frames=video_frames, initial_q=initial_q,
                  action_space=action_space, station=station, video=stem.with_suffix(".mp4").name, trial=trial)
    write_json(stem.with_suffix(".json"), result)
    return result


def run(output, socket_path, action_space, trials):
    from .dagger_scene import RandomizedWorkcell

    output.mkdir(parents=True, exist_ok=False)
    cell = RandomizedWorkcell(1, 201)
    episodes = []
    try:
        for trial in trials:
            result = run_episode(cell, trial, socket_path, action_space, output / f"episode-{trial['seed']}")
            episodes.append(result)
            write_json(output / "results.json", dict(episodes=episodes,
                                                     successes=sum(row["opened_door"] for row in episodes)))
            print(result, flush=True)
    finally:
        cell.env.close()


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
