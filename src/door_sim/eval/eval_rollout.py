import csv
import json
from contextlib import ExitStack
from time import monotonic

import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation

from door_sim.assets.workcell import ROOT
from door_sim.datagen.recording import write_json
from door_sim.env.workcell import Workcell
from door_sim.rpc.policy import Client
from .ensemble import TemporalEnsemble
from .score import FIELDS, score


def run(output, socket_path, action_space, layout):
    output.mkdir(parents=True, exist_ok=False)
    cell = Workcell(1, 201)
    results = []
    stations = ([dict(seed=s, station=cell.config["seed_station"]) for s in cell.config["eval_resets"]]
                if layout == "nominal" else json.loads((ROOT / "configs/workcell/unseen.json").read_text()))
    for trial in stations:
        seed, station = trial["seed"], trial["station"]
        cell.reset(seed, np.asarray([station]))
        initial_q = cell.q()[0].copy()
        ensemble = TemporalEnsemble()
        physical = []
        stem = output / f"episode-{seed}"
        numeric_abort = ""
        with ExitStack() as stack:
            client = Client(socket_path, action_space)
            stack.callback(client.close)
            video = stack.enter_context(imageio.get_writer(stem.with_suffix(".mp4"), fps=30, codec="libx264",
                                                           macro_block_size=1, ffmpeg_log_level="error"))
            with stem.with_suffix(".csv").open("x") as stream:
                writer = csv.writer(stream)
                writer.writerow(["physics_tick", *FIELDS, *[f"pre_q_meas_{i+1}" for i in range(7)],
                                 *[f"issued_joint_{i+1}" for i in range(7)]])
                video_frames = 0
                for _ in range(360):
                    try:
                        obs = cell.observe()
                        video.append_data(np.concatenate((obs["wrist_rgb"][0], obs["ego_rgb"][0]), axis=1))
                        video_frames += 1
                        chunk = client.infer(monotonic(), obs)
                        action = ensemble.action(chunk)
                        if action_space == "eef_pose":
                            ik = np.r_[action[:3], Rotation.from_rotvec(action[3:6]).as_quat(), action[6]]
                            joint = cell.ik(ik[None])
                        else:
                            joint = action[None]
                        trace = cell.step(joint)[0]
                    except FloatingPointError as error:
                        numeric_abort = str(error)
                        break
                    writer.writerows((len(physical)+k+1, *s, *obs["q_meas"][0], *joint[0]) for k, s in enumerate(trace))
                    physical.extend(trace)
                    if np.abs(trace[:, 7:]).max() > 5. or score(physical)["opened_door"]:
                        break
                if not numeric_abort:
                    wrist, ego = cell.images()
                    video.append_data(np.concatenate((wrist[0], ego[0]), axis=1))
                    video_frames += 1
        result = score(physical) if physical else dict(reached_knob=False, grasped_knob=False, unlocked_latch=False,
                                                       opened_door=False, peak_joint_vel_rad_s=None, max_arm_collision_n=None)
        if numeric_abort:
            result.update(failure_stage="nonfinite", error=numeric_abort, opened_door=False)
        result.update(reset_seed=seed, frames=len(physical)//4, video_frames=video_frames, initial_q=initial_q.tolist(), action_space=action_space,
                      station=station, video=stem.with_suffix(".mp4").name)
        write_json(stem.with_suffix(".json"), result)
        results.append(result)
        write_json(output / "results.json", dict(episodes=results, successes=sum(r["opened_door"] for r in results)))
        print(result, flush=True)
    cell.env.close()
