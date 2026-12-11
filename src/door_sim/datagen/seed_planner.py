"""Collision-planned approach followed by a single twist and a single hinge arc."""
import tempfile

import h5py
import numpy as np
import torch
from curobo.types.math import Pose
from curobo.types.state import JointState
from scipy.spatial.transform import Rotation, Slerp

from door_sim.env.contract import OPEN, ik_action
from door_sim.env.workcell import Workcell
from door_sim.eval.score import score
from .planning import planner, seed_stream
from .recording import Episode, write_json
from .retiming import hinge_arc, joint_speed_profile


def smooth(u):
    return u*u*(3 - 2*u)


def approach(engine, grasp, frames=106):
    pre = grasp.copy()
    pre[:3, 3] -= .06 * pre[:3, 0]
    if not engine.update_world_and_plan_motion(target_pose=torch.tensor(pre, dtype=torch.float32), env_id=0):
        raise RuntimeError("cuRobo could not reach the 6 cm pregrasp")
    first = np.stack([p.numpy() for p in engine.get_planned_poses()])
    plan = engine.current_plan
    start = JointState.from_position(plan.position[-1:], joint_names=plan.joint_names)
    start = start.get_ordered_joint_state(engine.motion_gen.kinematics.joint_names)
    goal = Pose.from_matrix(torch.as_tensor(grasp[None], dtype=torch.float32, device=plan.position.device))
    result = engine.motion_gen.plan_single(start, goal, engine.plan_config)
    if not result.success.item():
        raise RuntimeError(f"cuRobo final approach failed with {result.status}")
    ee = engine.motion_gen.compute_kinematics(result.get_interpolated_plan()).ee_pose
    second = ee.get_matrix().cpu().numpy()
    # Parameterize both plans by combined translation and rotation length. The pregrasp is an interior knot.
    poses = np.concatenate((first, second[1:]))
    rotations = Rotation.from_matrix(poses[:, :3, :3])
    distances = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1) + .12*(rotations[:-1].inv()*rotations[1:]).magnitude()
    length = np.r_[0., np.cumsum(distances)]
    split = length[len(first)-1]
    keep = np.r_[True, np.diff(length) > 1e-9]
    points = np.arange(1, frames+1) / frames * length[-1]
    path = np.broadcast_to(np.eye(4), (frames, 4, 4)).copy()
    path[:, :3, :3] = Slerp(length[keep], rotations[keep])(points).as_matrix()
    path[:, :3, 3] = np.column_stack([np.interp(points, length[keep], axis[keep]) for axis in poses[:, :3, 3].T])
    for point, pose in zip(points, path, strict=True):
        yield pose, "transit" if point < split else "approach"


def collect(cell, engine, path, seed, offset, profile):
    cell.reset(seed, offset)
    grasp, center, _ = cell.sensors.geometry()
    grasp, center = grasp[0], center[0]
    door = np.linalg.solve(cell.mount, cell.body("door", "root"))[0]
    with h5py.File(path, "x") as f:
        ep = Episode(f, door, seed, offset[0])
        f.attrs['pull_profile'] = profile
        def move(pose, grip, phase):
            obs = {k: v[0] for k, v in cell.observe().items()}
            action = ik_action(pose, grip)
            joint = cell.ik(action[None])
            trace = cell.step(joint)[0]
            ep.append(obs, joint[0], action, trace, phase)
            if np.abs(trace[:, 7:]).max() > 5:
                raise RuntimeError(f"PhysX velocity exceeded 5 rad/s in {phase}")
            return trace[-1]
        for pose, phase in approach(engine, grasp):
            move(pose, OPEN, phase)
        for _ in range(14):
            sensed = move(grasp, 0., "grasp")
            if min(sensed[3:5]) >= 3.:
                break
        twist = grasp.copy()
        for u in np.arange(1, 37)/36:
            twist[:3, :3] = grasp[:3, :3] @ Rotation.from_euler("x", -48*smooth(u), degrees=True).as_matrix()
            move(twist, 0., "unlock")
        if profile == 'joint-speed':
            robot = cell.spec['assets']['robot']
            urdf = robot['directory'] / robot['semantics']['planning_files']['urdf']
            progress = joint_speed_profile(urdf, cell.q()[0, :6], twist, center)
        else:
            progress = smooth(np.arange(1, 121)/120)
        for target in hinge_arc(twist, center, progress):
            move(target, 0., "pull")
        for _ in range(12):
            move(target, 0., "hold")
        result = score(f["physical"][:])
        result.update(seed=seed, frames=ep.frames, seconds=ep.frames/30, file=path.name)
        f.attrs["success"] = bool(result["opened_door"])
        result["success"] = bool(f.attrs["success"])
        write_json(path.with_suffix(".json"), result)
        print(result, flush=True)
        if not f.attrs["success"]:
            raise RuntimeError(f"seed {seed} failed milestone/contact open gate ({result['failure_stage']})")


def run(output, layout, selected, profile):
    output.mkdir(parents=True, exist_ok=True)
    cell = Workcell(1, 101)
    resets = cell.config["seed_resets"]
    stations = ([cell.config["seed_station"]] * len(resets) if layout == "nominal" else cell.config["stratified_stations"])
    by_seed = dict(zip(resets, stations, strict=True))
    requested = selected or resets
    if len(set(requested)) != len(requested) or set(requested) - by_seed.keys():
        raise ValueError("expected distinct reset IDs from the configured seed cohort")
    with tempfile.TemporaryDirectory() as directory:
        cell.reset(requested[0], np.asarray([by_seed[requested[0]]]))
        engine = planner(cell, seed_stream(cell), 0, directory)
        for seed in requested:
            path = output / f"seed-{seed}.h5"
            try:
                collect(cell, engine, path, seed, np.asarray([by_seed[seed]]), profile)
            except (RuntimeError, FloatingPointError) as error:
                write_json(output / f"failure-{seed}.json", dict(seed=seed, file=path.name, error=str(error)))
                raise
    cell.env.close()
