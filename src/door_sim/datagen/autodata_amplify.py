"""Native SkillGen plans the transit and transforms the complete source segment before replay."""
from collections import Counter
from contextlib import ExitStack
import tempfile

import h5py
import numpy as np
from autodata_core.algorithms import SkillGen
from autodata_core.data_generator import DataGenerator
from autodata_interfaces.datastream import Datastream
from autodata_interfaces.motion_planners.curobo.pool import make_planner_pool

from door_sim.assets.workcell import ROOT, read_yaml
from door_sim.env.contract import OPEN, ik_action
from door_sim.env.workcell import Workcell
from door_sim.eval.score import score
from .planning import descriptors, planner
from .recording import Episode, annotation, write_json


def native_trajectory(generator, lane):
    algorithm = generator.algorithm
    eef = "link6"
    state = generator._initialize_eef_states()[eef]
    source = {eef: None}
    args = dict(data_generator=generator, env_id=lane, eef_name=eef, eef_state=state,
                all_randomized_subtask_boundaries=generator.randomize_subtask_boundaries(),
                runtime_subtask_constraints_dict={}, selected_src_demo_inds=source)
    transit = algorithm.plan_subtask_trajectory(**args)
    if not transit:
        return [], source[eef]
    planned, is_transit = transit
    assert is_transit
    state.current_trajectory = planned
    skill, is_transit = algorithm.plan_subtask_trajectory(**args)
    assert not is_transit
    actions = [(wp, "transit") for wp in planned] + [(wp, "skill") for wp in skill]
    return [(generator.datastream.target_eef_pose_to_action({eef: wp.pose}, wp.passthrough_action,
                                                            env_id=lane).numpy(), phase, wp.source_frame)
            for wp, phase in actions], source[eef]


def replay_batch(cell, generator, output, first, stations, seed_paths):
    # Reset both physical lanes even when only one more successful trajectory is needed.
    cell.reset(first, stations[np.arange(cell.env.num_envs) % len(stations)])
    plans = [native_trajectory(generator, i) for i in range(len(stations))]
    root = np.linalg.solve(cell.mount, cell.body("door", "root"))
    tool = np.linalg.solve(cell.mount, cell.body("robot", "link6"))
    actions = np.stack([ik_action(p, OPEN) for p in tool])
    records = []
    with ExitStack() as files:
        tapes = {}
        for i, (plan, source_index) in enumerate(plans):
            row = dict(attempt=first+i, reset_seed=first, station=stations[i].tolist(), source=seed_paths[source_index].name,
                       planned_frames=len(plan), status="planning_failed")
            records.append(row)
            if plan:
                path = output / f"attempt-{first+i:02d}.h5"
                tape = Episode(files.enter_context(h5py.File(path, "x")), root[i], first, stations[i])
                tape.file["planned_source_frame"] = np.asarray([frame for _, _, frame in plan], dtype=np.int32)
                tape.file.attrs["source_seed"] = seed_paths[source_index].name
                tapes[i] = tape
                row.update(file=path.name, status="replaying")
        active = set(tapes)
        for frame in range(max((len(p) for p, _ in plans), default=0)):
            if not active:
                break
            obs = cell.observe()
            for i in active:
                actions[i] = plans[i][0][frame][0]
            joint = cell.ik(actions)
            trace = cell.step(joint)
            for i in tuple(active):
                phase = plans[i][0][frame][1]
                tape = tapes[i]
                tape.append({k: v[i] for k, v in obs.items()}, joint[i], actions[i], trace[i], phase)
                unstable = np.abs(trace[i, :, 7:]).max() > 5.
                if unstable or frame+1 == len(plans[i][0]):
                    result = score(tape.file["physical"][:])
                    success = result["final_hinge_deg"] >= 30. and not unstable
                    tape.file.attrs["success"] = success
                    status = "success" if success else ("numerical_abort" if unstable else "replay_failed")
                    records[i].update(**result, status=status, frames=tape.frames)
                    active.remove(i)
    return records


def run(seeds, output):
    cfg = read_yaml(ROOT / "configs/autodata/pool.yaml")
    lanes, target = cfg["parallel_envs"], cfg["training_episodes"]
    if target < lanes or not 1 <= cfg["shared_planners"] <= lanes:
        raise ValueError("the planner pool must fit the physical lanes and training cohort")
    output.mkdir(parents=True, exist_ok=False)
    paths = sorted(seeds.glob("seed-*.h5"))
    if len(paths) != 5:
        raise ValueError("expected the five physical planner seeds")
    annotation(paths, output / "sources.hdf5")
    cell = Workcell(lanes, 1206)
    bounds = np.asarray(cell.config["station_bounds"])
    rng = np.random.default_rng(cell.config["station_rng"])
    stations = list(rng.uniform(*bounds.T, size=(target, 3)))
    np.random.seed(cell.config["station_rng"])
    write_json(output / "initial_stations.json", np.asarray(stations).tolist())
    cell.reset(0, np.asarray(stations[:lanes]))
    task, embodiment = descriptors()
    stream = Datastream(cell.env, task, embodiment, source_dataset_path=str(output / "sources.hdf5"), uses_start_signals=True)
    records = []
    with tempfile.TemporaryDirectory() as directory:
        pool_size = cfg["shared_planners"]
        pool = make_planner_pool(lanes, pool_size, lambda i: planner(cell, stream, i, directory, pool_size))
        generator = DataGenerator(stream, SkillGen(pool))
        successes = 0
        while successes < target:
            first = len(records)
            batch_size = min(lanes, target-successes)
            if first == len(stations):
                stations.extend(rng.uniform(*bounds.T, size=(batch_size, 3)))
            batch = np.asarray(stations[first:first+batch_size])
            records.extend(replay_batch(cell, generator, output, first, batch, paths))
            counts = Counter(r["status"] for r in records)
            successes = counts["success"]
            initial = Counter(r["status"] for r in records[:target])
            write_json(output / "results.json", dict(attempts=len(records), counts=counts, initial_counts=initial, episodes=records))
            print("SkillGen", len(records), dict(counts), flush=True)
    cell.env.close()
