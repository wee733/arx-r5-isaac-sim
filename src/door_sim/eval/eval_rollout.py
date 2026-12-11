import csv
import json
from time import monotonic

import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation

from door_sim.assets.workcell import ROOT
from door_sim.datagen.recording import write_json
from door_sim.rpc.policy import Client
from .ensemble import TemporalEnsemble
from .score import FIELDS, OpenTracker, score


def run_episode(cell, trial, socket_path, action_space, stem, *, reset_cell=None, extra=None):
    seed, station = trial["seed"], trial["station"]
    if reset_cell is None:
        cell.reset(seed, np.asarray([station]))
    else:
        reset_cell(cell, trial)
    initial_q = cell.q()[0].tolist()
    ensemble = TemporalEnsemble()
    tracker = OpenTracker()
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
                    chunk = client.infer(monotonic(), obs)
                    action = ensemble.action(chunk)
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
                writer.writerows((len(physical)+k+1, *s, *obs["q_meas"][0], *cell.last[0]) for k, s in enumerate(trace))
                physical.extend(trace)
                tracker.update(trace)
                if tracker.overspeed or tracker.opened:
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
    result = score(physical) if physical else dict(reached_knob=False, grasped_knob=False, unlocked_latch=False,
                                                   opened_door=False, peak_joint_vel_rad_s=None, max_arm_collision_n=None)
    if abort_stage:
        result.update(failure_stage=abort_stage, error=abort_error, opened_door=False)
    result.update(reset_seed=seed, frames=len(physical)//4, video_frames=video_frames, initial_q=initial_q,
                  action_space=action_space, station=station, video=stem.with_suffix(".mp4").name)
    if extra:
        result.update(extra)
    write_json(stem.with_suffix(".json"), result)
    return result


def run_trials(cell, trials, output, socket_path, action_space, *, reset_cell=None, extra_fn=None):
    results = []
    try:
        for trial in trials:
            extra = extra_fn(trial) if extra_fn is not None else None
            result = run_episode(cell, trial, socket_path, action_space, output / f"episode-{trial['seed']}",
                                 reset_cell=reset_cell, extra=extra)
            results.append(result)
            write_json(output / "results.json", dict(episodes=results, successes=sum(r["opened_door"] for r in results)))
            print(result, flush=True)
    finally:
        cell.env.close()


def run(output, socket_path, action_space, layout):
    from door_sim.env.workcell import Workcell

    output.mkdir(parents=True, exist_ok=False)
    cell = Workcell(1, 201)
    stations = ([dict(seed=s, station=cell.config["seed_station"]) for s in cell.config["eval_resets"]]
                if layout == "nominal" else json.loads((ROOT / "configs/workcell/unseen.json").read_text()))
    run_trials(cell, stations, output, socket_path, action_space)
