"""Reconstruct Round 2, train the privileged RSL-RL teacher, and score CPU PhysX."""
import argparse
import copy
import importlib.metadata
import json
import math
import sys
import traceback
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from door_sim.assets.workcell import ROOT, load_workcell
from door_sim.datagen.recording import write_json
from door_sim.env.contract import OPEN, finite, matrices
from door_sim.eval.score import FIELDS, MAX_CONTACT_FORCE_N, score

from .dr import (FRICTION_BUCKETS, HANDLE_D, HANDLE_K, HINGE_D, JOINT_JITTER, PANEL_MASS, PHYSICS_RANGES,
                 STATION_LIMIT, UNSEEN_PATH, load_trials, physics_for_trial)

OUTPUT = ROOT / "generated/round3_rl_dagger"
DATA = ROOT / "generated/clean_round2"
SEED = 1206
EXPECTED_EPISODES, EXPECTED_FRAMES = 105, 22999
RSL_VERSION = "5.4.1"
RSI_PHASES = ("pre_grasp", "approach_end", "unlocked", "mid_pull")
RSI_VAL_SOURCE = "seed-104.h5"
PULL_MIX = (0., 0., 0., .60, .40)
PULL_ITERS, VAL_RESETS = 50, 100
DR_MIN_ITERS, DR_MAX_ITERS = 120, 150
PPO_LR, EXPLORATION_STD = 2e-4, .22


def cohort(root):
    seeds = sorted((root / "stratified").glob("seed-*.h5"))
    skillgen = root / "skillgen"
    rows = json.loads((skillgen / "results.json").read_text())["episodes"]
    successes = [skillgen / row["file"] for row in rows if row["status"] == "success"]
    if len(seeds) != 5 or len(successes) != 100 or len(set(successes)) != 100:
        raise ValueError("Expected five stratified sources and 100 distinct successful SkillGen replays")
    return seeds + successes


def expert_recording(path):
    with h5py.File(path) as f:
        state = finite(f["obs/state"][:], "expert state")
        q = finite(f["obs/q_meas"][:], "expert encoders")
        eef = finite(f["obs/eef_meas"][:], "expert tool pose")
        command = finite(f["action_joint"][:], "expert command")
        physical = finite(f["physical"][:], "expert substeps")
        door_reset = finite(f["door_in_mount_at_reset"][()], "expert door reset frame")
        station = finite(f.attrs["station"], "expert station")
        columns = list(f["physical"].attrs["columns"])
        if (not f.attrs["success"] or int(f.attrs["fps"]) != 30 or columns != FIELDS or door_reset.shape != (4, 4)
                or state.shape != (len(command), 20) or command.shape != q.shape or q.shape != (len(state), 7)
                or eef.shape != (len(q), 6) or physical.shape != (len(q) * 4, len(FIELDS))
                or station.shape != (3,) or (np.abs(station) > STATION_LIMIT).any()):
            raise ValueError(f"Invalid expert recording {path}")
    np.testing.assert_array_equal(state[:, :7], q)
    np.testing.assert_array_equal(state[:, 14:], eef)
    np.testing.assert_allclose(q[1:] + state[1:, 7:14], command[:-1], rtol=0., atol=1e-6)
    if not np.isin(command[:, 6], np.array([0., OPEN], np.float32)).all() or (physical[:, [3, 4, 6]] < 0).any():
        raise ValueError(f"Invalid grip command or contact magnitude: {path}")
    return state, q, eef, command, physical, door_reset, station


def extract_rsi(data, output):
    sources = {row["file"]: row["source"] for row in
               json.loads((data / "skillgen/results.json").read_text())["episodes"] if row["status"] == "success"}
    phases = {split: [[] for _ in RSI_PHASES] for split in ("train", "val")}
    manifest = {split: {} for split in phases}
    frame_count = 0
    for path in cohort(data):
        _, q, _, command, physical, _, station = expert_recording(path)
        # Observation row t follows the last physics substep of command t - 1.
        before = physical[3:-1:4]
        hinge, handle, latch, _, _, distance = before[:, :6].T
        grasp_seen = np.logical_or.accumulate(physical[:, 3:5].min(axis=1) >= 3.)[3:-1:4]
        unlock_seen = np.logical_or.accumulate((physical[:, 1] >= 43.5) & (physical[:, 2] >= .0154))[3:-1:4]
        open_grip = (q[1:, 6] >= .024) & (command[:-1, 6] == np.float32(OPEN))
        before_grasp = open_grip & ~grasp_seen & (handle < 5.) & (hinge < 2.)
        substeps = physical.reshape(-1, 4, len(FIELDS))[:-1]
        closed = command[:-1, 6] == 0.
        valid = closed & ((substeps[:, :, 5] <= .015) & (substeps[:, :, 3:5].min(axis=2) >= 3.)).all(axis=1)
        masks = ((distance >= .03) & (distance <= .08) & before_grasp,
                 (distance <= .015) & before_grasp,
                 (handle >= 43.5) & (latch >= .0154) & (hinge < 3.) & valid,
                 (hinge >= 8.) & (hinge <= 25.) & unlock_seen & valid)
        arm = np.column_stack((q[1:], q[1:, 6]))
        door = np.column_stack((np.deg2rad(hinge), np.deg2rad(handle), latch))
        rows = np.column_stack((np.broadcast_to(station, (len(before), 3)), arm, door, command[:-1])).astype(np.float32)
        source = path.name if path.parent.name == "stratified" else sources[path.name]
        split = "val" if source == RSI_VAL_SOURCE else "train"
        for phase, mask in zip(phases[split], masks, strict=True):
            phase.append(rows[mask])
        manifest[split][str(path.relative_to(data))] = source
        frame_count += len(before)

    if frame_count != EXPECTED_FRAMES:
        raise ValueError(f"Unexpected RSI cohort: {frame_count} aligned frames")
    counts = {}
    for split, banks in phases.items():
        phase_counts = np.array([sum(map(len, phase)) for phase in banks], dtype=np.int64)
        if (phase_counts == 0).any() or (split == "val" and (phase_counts[2:] < VAL_RESETS).any()):
            raise ValueError(f"Insufficient {split} snapshots: {phase_counts}")
        bank = np.concatenate([np.concatenate(phase) for phase in banks])
        np.savez_compressed(output / f"rsi_{split}.npz", phases=RSI_PHASES, phase_edges=np.r_[0, phase_counts.cumsum()],
                            station=bank[:, :3], q_arm=bank[:, 3:11], q_door=bank[:, 11:14], last_cmd=bank[:, 14:21])
        counts[split] = dict(zip(RSI_PHASES, phase_counts.tolist(), strict=True))
    write_json(output / "rsi_split.json", dict(frames=frame_count, counts=counts, sources=manifest))
    print(dict(episodes=EXPECTED_EPISODES, frames=frame_count, snapshots=counts), flush=True)


def load_rsi(path):
    with np.load(path, allow_pickle=False) as source:
        edges = source["phase_edges"]
        if (tuple(source["phases"]) != RSI_PHASES or edges.dtype != np.int64 or edges.shape != (len(RSI_PHASES) + 1,)
                or edges[0] != 0 or (np.diff(edges) <= 0).any()):
            raise ValueError(f"Invalid RSI stage boundaries: {path}")
        bank = {"phase_edges": edges}
        for name, width in (("station", 3), ("q_arm", 8), ("q_door", 3), ("last_cmd", 7)):
            values = finite(source[name], f"RSI {name}")
            if values.dtype != np.float32 or values.shape != (edges[-1], width):
                raise ValueError(f"Invalid RSI {name} array: {path}")
            bank[name] = values
    if ((np.abs(bank["station"]) > STATION_LIMIT).any()
            or not np.array_equal(bank["q_arm"][:, 6], bank["q_arm"][:, 7])
            or not np.isin(bank["last_cmd"][:, 6], np.array([0., OPEN], np.float32)).all()
            or (bank["last_cmd"][edges[2]:, 6] != 0.).any()):
        raise ValueError(f"Invalid RSI station or finger state: {path}")
    return bank


def joint_chain(stage, paths):
    from pxr import UsdPhysics

    def transform(position, quaternion):
        return matrices(np.asarray(position), Rotation.from_quat([*quaternion.GetImaginary(), quaternion.GetReal()]))

    chain = []
    for path in paths:
        joint = UsdPhysics.RevoluteJoint(stage.GetDefaultPrim().GetPrimAtPath(path))
        a = transform(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
        b = transform(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
        axis = np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())]
        chain.append((a, axis, np.linalg.inv(b)))
    return chain


def fk(root, chain, q):
    for (a, axis, b), angle in zip(chain, q.T, strict=True):
        root = root @ a @ matrices(np.zeros((len(q), 3)), Rotation.from_rotvec(angle[:, None] * axis)) @ b
    return root


def reconstruct(data, output):
    from pxr import Usd, UsdGeom
    from .rl_env import (CLEAR_DEG, GRASP_AXES, GRASP_DISTANCE, GRASP_FORCE, OBS_DIM, SUBSTEPS, TCP_LENGTH,
                         UNLOCK_DEG, UNLOCK_LATCH_M, opening_tangent, privileged)

    workcell, spec = load_workcell()
    recorded_lead = workcell["max_joint_lead_rad"]
    door, robot = (spec["assets"][key] for key in ("door", "robot"))
    door_stage, arm_stage = Usd.Stage.Open(door["usd"]), Usd.Stage.Open(robot["usd"])
    sem = door["semantics"]
    door_chain = joint_chain(door_stage, [sem["joints"][k] for k in ("hinge", "actuator")])
    arm_chain = joint_chain(arm_stage, robot["semantics"]["joints"]["arm"])
    root = door_stage.GetDefaultPrim()
    target = root.GetPrimAtPath(sem["frames"]["grasp_target"])
    cache = UsdGeom.XformCache()
    offset = np.asarray(cache.ComputeRelativeTransform(target, target.GetParent())[0]).T[:3, 3]
    authored_knob = np.linalg.solve(np.asarray(cache.GetLocalToWorldTransform(root.GetChild("root"))).T,
                                   np.asarray(cache.GetLocalToWorldTransform(target)).T)[:3, 3]
    paths = cohort(data)
    observations, actions, distance_errors, reset_errors, eef_errors = [], [], [], [], []
    full_fk_errors, command_errors = [], []
    for path in paths:
        state, q, eef, command, physical, door_reset, _ = expert_recording(path)
        # HDF5 rows are pre-command; their four recorded samples follow that command.
        before = np.concatenate((np.zeros((1, len(FIELDS)), np.float32), physical[SUBSTEPS-1:-1:SUBSTEPS]))
        angle = np.deg2rad(before[:, :2].astype(np.float64))
        panel = fk(door_reset, door_chain[:1], angle[:, :1])
        handle = fk(panel, door_chain[1:], angle[:, 1:])
        knob = handle[:, :3, :3] @ offset + handle[:, :3, 3]
        rot = Rotation.from_rotvec(eef[:, 3:].astype(np.float64))
        measured_tcp = eef[:, :3] + TCP_LENGTH * rot.as_matrix()[:, :, 0]
        tool_fk = fk(np.eye(4), arm_chain, q[:, :6].astype(np.float64))
        tcp_fk = tool_fk[:, :3, 3] + TCP_LENGTH * tool_fk[:, :3, 0]
        eef_errors.append(np.linalg.norm(tcp_fk - measured_tcp, axis=1))
        distance = np.linalg.norm(knob - measured_tcp, axis=1)
        distance_errors.append(np.abs(distance[1:] - before[1:, 5]))
        fk_distance = np.linalg.norm(knob - tcp_fk, axis=1)
        full_fk_errors.append(np.abs(fk_distance[1:] - before[1:, 5]))
        reset_knob = door_reset[:3, :3] @ authored_knob + door_reset[:3, 3]
        reset_errors.append(abs(distance[0] - np.linalg.norm(reset_knob - measured_tcp[0])))
        door_state = np.column_stack((angle, before[:, 2]))
        contacts = before[:, [3, 4, 6]]
        interval = physical.reshape(-1, SUBSTEPS, len(FIELDS))
        centered = interval[:, :, 5] <= GRASP_DISTANCE
        bilateral = interval[:, :, 3:5].min(axis=2) >= GRASP_FORCE
        valid = np.r_[False, ((command[:, 6] == 0.) & (centered & bilateral).all(axis=1))[:-1]]
        unlock = ((interval[:, :, 1] >= UNLOCK_DEG) & (interval[:, :, 2] >= UNLOCK_LATCH_M)).any(axis=1)
        flags = np.column_stack((valid, np.logical_or.accumulate(valid & np.r_[False, unlock[:-1]]), before[:, 0] >= CLEAR_DEG))
        hinge_vel = np.r_[0., np.deg2rad((interval[:-1, -1, 0] - interval[:-1, -2, 0]).astype(float)) * 120.]
        center = door_reset[:3, :3] @ door_chain[0][0][:3, 3] + door_reset[:3, 3]
        radial = torch.as_tensor(knob - center, dtype=torch.float32)
        tangent = opening_tangent(radial.new_tensor((0., 0., -1.)).expand_as(radial), radial)
        tensors = [torch.as_tensor(x, dtype=torch.float32) for x in
                   (state, before[:, 7:], eef[:, :3], rot.as_quat(), knob,
                    Rotation.from_matrix(panel[:, :3, :3] @ GRASP_AXES).as_quat(), door_state, contacts,
                    np.zeros((len(q), 6)), tangent, hinge_vel[:, None], flags, np.logical_or.accumulate(valid))]
        # The reset row has no preceding PhysX sample, so it is outside the aligned cohort.
        observations.append(privileged(*tensors).numpy()[1:])
        delta = (command[:, :6] - q[:, :6]) / recorded_lead
        if (np.abs(delta) > 1.0 + 2e-6).any():
            raise ValueError(f"Recorded command exceeds the Round 2 action contract: {path}")
        arm_action = delta[1:].clip(-1, 1)
        command_errors.append(np.abs(q[1:, :6] + recorded_lead * arm_action - command[1:, :6]))
        actions.append(np.column_stack((arm_action, np.where(command[1:, 6] > 0., 1., -1.))).astype("f4"))
    obs, action = np.concatenate(observations), np.concatenate(actions)
    errors = np.concatenate(distance_errors)
    if obs.shape != (EXPECTED_FRAMES, OBS_DIM) or len(paths) != EXPECTED_EPISODES:
        raise ValueError(f"Unexpected reconstructed cohort: {len(paths)} episodes, shape {obs.shape}")
    report = dict(episodes=len(paths), frames=len(obs), observation_dim=OBS_DIM, aligned_physx_rows=len(errors),
                  raw_frames=len(obs) + len(reset_errors), unpaired_reset_rows=len(reset_errors), max_tcp_distance_error_m=float(max(errors.max(), max(reset_errors))),
                  max_logged_tcp_distance_error_m=float(errors.max()),
                  max_full_fk_tcp_distance_error_m=float(np.concatenate(full_fk_errors).max()),
                  max_action_roundtrip_error_rad=float(np.concatenate(command_errors).max()), max_reset_tcp_distance_error_m=float(max(reset_errors)),
                  max_arm_fk_tcp_vector_error_m=float(np.concatenate(eef_errors).max()),
                  nonfinite_values=int((~np.isfinite(obs)).sum()), max_abs_action=float(np.abs(action).max()),
                  source_files=[str(path.relative_to(data)) for path in paths])
    if max(report["max_tcp_distance_error_m"], report["max_full_fk_tcp_distance_error_m"]) >= 1e-5 or report["nonfinite_values"]:
        raise ValueError(f"FK acceptance failed: {report}")
    write_json(output / "fk_report.json", report)
    print({k: v for k, v in report.items() if k != "source_files"}, flush=True)


def make_env(count, device, randomize, seed=SEED, **reset):
    from .rl_env import DoorTeacherEnv
    return DoorTeacherEnv(count, seed, device, randomize=randomize, **reset)


def probe(output):
    from autodata_utils.tensor_utils import as_torch
    from .rl_env import ACTION_DIM

    env = make_env(2, "cuda:0", True)
    try:
        env.reset()

        def readback():
            p = env.physics.cpu().numpy().copy()
            view = env.door.root_view
            joints = env.door.map_joint_ids_to_backend(env.drive_joints)
            panel, = env.door.map_body_ids_to_backend([env.panel_id])
            k = as_torch(view.get_dof_stiffnesses())[:, joints].cpu().numpy().copy()
            d = as_torch(view.get_dof_dampings())[:, joints].cpu().numpy().copy()
            mass = as_torch(view.get_masses())[:, panel].cpu().numpy().copy()
            inertia = as_torch(view.get_inertias())[:, panel].cpu().numpy().copy()
            np.testing.assert_allclose(k, np.column_stack((p[:, 3], HANDLE_K * p[:, 0])), atol=1e-6)
            np.testing.assert_allclose(d, np.column_stack((HINGE_D * p[:, 2], HANDLE_D * p[:, 1])), atol=1e-6)
            np.testing.assert_allclose(mass, PANEL_MASS * p[:, 4], atol=1e-6)
            np.testing.assert_allclose(inertia, p[:, 4, None] * env.panel_inertia.cpu().numpy(), atol=1e-6)
            result = dict(physics=p.tolist(), stiffness=k.tolist(), damping=d.tolist(), panel_mass_kg=mass.tolist(),
                          panel_inertia=inertia.tolist())
            for name, material in zip(("door_handle", "link7_link8"), env.materials, strict=True):
                actual = as_torch(material.view.get_material_properties())[:, material.shapes].numpy().copy()
                bucket = (p[:, 5, None] == np.asarray(FRICTION_BUCKETS, dtype="f4")).argmax(axis=1)
                np.testing.assert_allclose(actual, material.buckets[bucket].numpy(), atol=1e-6)
                result[name] = actual.tolist()
            return result

        first = readback()
        for key in first:
            assert not np.array_equal(first[key][0], first[key][1]), key
        env._reset_idx(torch.tensor([1], device=env.device, dtype=torch.int32))
        second = readback()
        for key in first:
            np.testing.assert_array_equal(second[key][0], first[key][0])
            assert not np.array_equal(second[key][1], first[key][1]), key
        action = torch.zeros((env.num_envs, ACTION_DIM), device=env.device)
        action[:, -1] = 1.
        obs, reward, _, _, _ = env.step(action)
        report = dict(device=env.device, num_envs=2, first_reset=first, partial_reset=second,
                      trace_shape=list(env.trace.shape), obs_shape=list(obs["policy"].shape),
                      obs_finite=bool(torch.isfinite(obs["policy"]).all()), reward_finite=bool(torch.isfinite(reward).all()))
        write_json(output / "dr_probe.json", report)
        print(report, flush=True)
    finally:
        env.close()


def rsl_config(iters, seed, save_interval):
    from .rl_env import DISCOUNT

    actor = dict(class_name="MLPModel", hidden_dims=[256, 256, 128], activation="elu", obs_normalization=True)
    return dict(seed=seed, num_steps_per_env=32, max_iterations=iters, save_interval=save_interval, logger="tensorboard",
                check_for_nan=True, obs_groups={"actor": ["policy"], "critic": ["policy"]},
                critic=copy.deepcopy(actor), actor=actor | {
                    "distribution_cfg": dict(class_name="GaussianDistribution", init_std=EXPLORATION_STD, std_type="log")},
                algorithm=dict(class_name="PPO", num_learning_epochs=5, num_mini_batches=8, learning_rate=PPO_LR,
                               schedule="fixed", gamma=DISCOUNT, lam=0.95, entropy_coef=0.0005, desired_kl=0.01,
                               max_grad_norm=1., clip_param=0.2, value_loss_coef=1.0, use_clipped_value_loss=True,
                               rnd_cfg=None, symmetry_cfg=None))


def export_actor(actor, path):
    torch.jit.script(actor.as_jit().cpu().eval()).save(str(path))


def export_teacher(actor, path):
    from .rl_env import ArmKinematics, HybridTeacher

    _, spec = load_workcell()
    policy = HybridTeacher(actor, ArmKinematics(spec["assets"]["robot"]))
    torch.jit.script(policy.eval()).save(str(path))


@torch.inference_mode()
def evaluate_link(env, actor, bank, path, seed, phases, iterations, minimum):
    from .rl_env import EPISODE_STEPS, OBS_SLICES, SPEED_LIMIT

    rng = np.random.default_rng(seed)
    edges = bank["phase_edges"]
    rows = []
    for phase in phases:
        lo, hi = edges[RSI_PHASES.index(phase):][:2]
        population = np.arange(lo, hi)
        repeats, extra = divmod(VAL_RESETS, len(population))
        rows.append(np.concatenate([rng.permutation(population) for _ in range(repeats)]
                                   + [rng.choice(population, extra, replace=False)]))
    rows = np.concatenate(rows)
    n = len(rows)
    train_bank, rng_state = env.rsi_bank, env.rng.get_state()
    totals = env.metric_totals.clone()
    env.rng.manual_seed(seed)
    env.rsi_bank = {key: torch.as_tensor(value, device=env.device) for key, value in bank.items()}
    env.eval_rows[:n] = torch.as_tensor(rows, device=env.device)

    obs, _ = env.reset()
    initial = obs["policy"][:n].clone()
    station = env.stations[:n].cpu().numpy().copy()
    physics = env.physics[:n].cpu().numpy().copy()
    ticks, cmds, actions = [], [], []
    finished = torch.zeros(n, dtype=torch.bool, device=env.device)
    control_steps = torch.zeros(n, dtype=torch.int32, device=env.device)
    for _ in range(EPISODE_STEPS):
        action = actor(obs["policy"])
        obs, _, dead, timeout, _ = env.step(action)
        ticks.append(env.trace[:n].clone())
        cmds.append(env.executed_cmd[:n].clone())
        actions.append(action[:n].clone())
        control_steps += ~finished
        finished |= (dead | timeout)[:n]
        if bool(finished.all()):
            break

    env.rsi_bank = train_bank
    env.rng.set_state(rng_state)
    env.metric_totals.copy_(totals)
    env.reset()

    physical, commands, actions = (torch.stack(values, dim=1).cpu().numpy() for values in (ticks, cmds, actions))
    initial, control_steps = initial.cpu().numpy(), control_steps.cpu().numpy()
    np.savez_compressed(path.with_suffix(".npz"), physical=physical, columns=FIELDS, commands=commands,
                        actions=actions, initial_observations=initial, control_steps=control_steps, snapshot_rows=rows,
                        station=station, physics=physics)
    report = dict(backend="GPU PhysX", iterations=iterations, physics_dr=env.randomize, seed=seed,
                  validation_source=RSI_VAL_SOURCE, phases={})
    for phase, indices in zip(phases, np.split(np.arange(n), len(phases)), strict=True):
        episodes = [dict(snapshot_row=int(rows[i]), first_open=bool(commands[i, 0, 6] > 0.),
                         start_grip=float(initial[i, 6] + initial[i, 13]),
                         start_d_tcp_m=float(np.linalg.norm(initial[i, OBS_SLICES["knob_rel_tcp"]])),
                         **score(physical[i, :control_steps[i]].reshape(-1, len(FIELDS)))) for i in indices]
        if phase == "mid_pull":
            successes = sum(
                ep["grasped_knob"] and ep["longest_open_s"] >= 0.5
                and ep["peak_joint_vel_rad_s"] <= SPEED_LIMIT
                and ep["max_single_finger_n"] <= MAX_CONTACT_FORCE_N
                for ep in episodes
            )
        else:
            successes = sum(ep["opened_door"] for ep in episodes)
        opens = sum(ep["first_open"] for ep in episodes)
        overspeed = sum(ep["peak_joint_vel_rad_s"] > SPEED_LIMIT for ep in episodes)
        grasped = sum(ep["grasped_knob"] for ep in episodes)
        peaks = [ep["max_single_finger_n"] for ep in episodes]
        phase_report = dict(trials=VAL_RESETS, successes=successes, first_open=opens,
                            unique_snapshots=len(np.unique(rows[indices])),
                            reached=sum(ep["reached_knob"] for ep in episodes),
                            grasped=grasped,
                            unlocked=sum(ep["unlocked_latch"] for ep in episodes),
                            overspeed=overspeed, median_peak_single_finger_n=float(np.median(peaks)),
                            max_single_finger_n=max(peaks),
                            passed=(successes >= minimum and grasped >= minimum and overspeed == 0
                                    and opens < 5 and max(peaks) <= MAX_CONTACT_FORCE_N),
                            episodes=episodes)
        report["phases"][phase] = phase_report
        print(path.stem, phase, {k: v for k, v in phase_report.items() if k != "episodes"}, flush=True)
    report["passed"] = all(phase["passed"] for phase in report["phases"].values())
    write_json(path, report)
    return report


def _make_runner(env, cfg, directory):
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from .rl_env import METRICS

    class TeacherRunner(OnPolicyRunner):
        def __init__(self, wrapped):
            self.history = []
            self.last_totals = np.zeros((2, len(METRICS)))
            super().__init__(wrapped, copy.deepcopy(cfg), log_dir=str(directory / "ppo"), device=wrapped.device)

        def save(self, path, infos=None):
            super().save(path, infos)
            step = self.current_learning_iteration + 1
            if self.history and step == self.history[-1]["iteration"]:
                return
            totals = env.metric_totals.cpu().numpy().copy()
            window = totals - self.last_totals
            self.last_totals = totals
            stats = dict(iteration=step, reset_mix=env.reset_mix, learning_rate=self.alg.learning_rate)
            for label, values in zip(("home", "rsi"), window, strict=True):
                count, success, overspeed, reach, grasp, unlock, force, starts = values
                stats.update({f"{label}_{key}": int(value) for key, value in (
                    ("episodes", count), ("successes", success), ("overspeed", overspeed), ("reached", reach),
                    ("grasped", grasp), ("unlocked", unlock), ("starts", starts),
                )})
                stats[f"{label}_success_rate"] = float(success / count) if count else None
                stats[f"{label}_mean_peak_force"] = float(force / count) if count else None
            self.history.append(stats)
            write_json(directory / "ppo_curve.json", self.history)
            print("PPO", stats, flush=True)

    return TeacherRunner(RslRlVecEnvWrapper(env))


def train_pull_stage1(args, output, bank, val):
    stage1_dir = output / "pull_stage1"
    stage1_dir.mkdir(exist_ok=True)
    cfg = rsl_config(PULL_ITERS, args.seed, args.save_interval)
    torch.manual_seed(args.seed)
    env = make_env(args.num_envs, "cuda:0", False, args.seed, reset_mix=PULL_MIX, rsi_bank=bank)
    try:
        runner = _make_runner(env, cfg, stage1_dir)
        with torch.inference_mode():
            env.reset()
        runner.last_totals = env.metric_totals.cpu().numpy().copy()
        runner.learn(num_learning_iterations=PULL_ITERS)
        actor = runner.alg.actor.as_jit().to(env.device).eval()
        report = evaluate_link(env, actor, val, stage1_dir / "stage1.json", args.seed + 1,
                               ("unlocked", "mid_pull"), PULL_ITERS, 85)
        if not report["passed"]:
            raise RuntimeError(f"Stage-1 nominal pull failed after {PULL_ITERS} iterations; see {stage1_dir / 'stage1.json'}")
        checkpoint = stage1_dir / "continuation.pt"
        runner.save(str(checkpoint))
        return checkpoint
    finally:
        env.close()


def train(args, output):
    from .rl_env import ACTION_DIM, MAX_LEAD, OBS_DIM, OBS_GROUPS

    source = args.rsi_dir
    directory = output / "link4_dr"
    directory.mkdir(exist_ok=True)
    bank = load_rsi(source / "rsi_train.npz")
    val = load_rsi(source / "rsi_val.npz")
    if args.init_checkpoint is not None:
        checkpoint = args.init_checkpoint
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing --init-checkpoint: {checkpoint}")
    else:
        checkpoint = train_pull_stage1(args, output, bank, val)
    cfg = rsl_config(DR_MAX_ITERS, args.seed, args.save_interval)
    torch.manual_seed(args.seed)
    metadata = dict(schema_version=6, runtime="rsl-rl-lib " + RSL_VERSION, seed=args.seed, policy_hz=30,
                    physics_hz=120, obs_dim=OBS_DIM, obs_groups=OBS_GROUPS, action_dim=ACTION_DIM,
                    max_lead=MAX_LEAD, gripper_hysteresis=[-.05, .5], num_envs=args.num_envs,
                    rsl_config=cfg, reset_categories=("home", *RSI_PHASES), reset_mix=PULL_MIX,
                    physics_dr=True, checkpoint_source=str(checkpoint),
                    physics_ranges=PHYSICS_RANGES, friction_buckets=FRICTION_BUCKETS, station_limit=STATION_LIMIT,
                    contact_rsi_wrist_jitter_rad=JOINT_JITTER,
                    rsi_snapshots=dict(zip(RSI_PHASES, np.diff(bank["phase_edges"]).tolist(), strict=True)),
                    validation_source=RSI_VAL_SOURCE)
    write_json(directory / "training_config.json", metadata)

    env = make_env(args.num_envs, "cuda:0", True, args.seed, reset_mix=PULL_MIX, rsi_bank=bank)
    try:
        runner = _make_runner(env, cfg, directory)
        runner.load(str(checkpoint), load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False},
                    map_location=env.device)
        with torch.no_grad():
            for model in (runner.alg.actor, runner.alg.critic):
                normalizer = model.obs_normalizer
                zero_std = normalizer.std == 0.
                if bool(zero_std.any()):
                    normalizer._var[:, zero_std] = 1.
                    normalizer._std[:, zero_std] = 1.
            runner.alg.actor.distribution.log_std_param.fill_(math.log(EXPLORATION_STD))
        runner.current_learning_iteration = 0
        with torch.inference_mode():
            env.reset()
        runner.last_totals = env.metric_totals.cpu().numpy().copy()

        completed = 0
        for iterations in (DR_MIN_ITERS, DR_MIN_ITERS + 15, DR_MAX_ITERS):
            runner.current_learning_iteration = completed
            runner.learn(num_learning_iterations=iterations - completed)
            completed = iterations
            actor = runner.alg.actor.as_jit().to(env.device).eval()
            path = directory / f"heldout_iter{iterations}.json"
            report = evaluate_link(env, actor, val, path, args.seed + 1, ("unlocked", "mid_pull"), iterations, 85)
            if report["passed"]:
                export_actor(runner.alg.actor, directory / "link4_dr_actor.pt")
                write_json(directory / "link4_dr.json", report)
                return
        raise RuntimeError(f"Link 4 DR failed after {DR_MAX_ITERS} iterations; see {path}")
    finally:
        env.close()


@torch.inference_mode()
def eval_cpu_checkpoint(env, checkpoint, output, suites, *, max_steps):
    from .rl_env import MAX_LEAD, OBS_DIM, OBS_SLICES, PULL_ROLL_RAD, SPEED_LIMIT, SUBSTEPS, lm, rotvec_quat

    policy = torch.jit.load(str(checkpoint), map_location="cpu").eval()
    samples_dir = output / "trajectories"
    samples_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for label, randomize, rows in suites:
        results = []
        for row in rows:
            env.stations[0] = env.tensor(row["station"])
            env.physics[0] = env.tensor(physics_for_trial(row, randomize=randomize))
            obs, _ = env.reset(seed=row["seed"])
            contact = torch.zeros(1, dtype=torch.bool)
            physical, hold, inputs, targets, commands, contact_trace, frame_errors = [], [], [], [], [], [], []
            for _ in range(max_steps):
                x = obs["policy"]
                inputs.append(x[0].numpy().copy())
                _, tool, _, panel = env._measure()
                expected = lm.quat_mul(panel, env.grasp_rotation)
                observed = policy.grasp_frame(x)
                error = lm.axis_angle_from_quat(lm.quat_mul(lm.quat_conjugate(expected), observed)).norm()
                tool_x = x.new_tensor([[1., 0., 0.]])
                stage = lm.quat_mul(expected, lm.quat_from_angle_axis(env.grasp_seen.float() * PULL_ROLL_RAD, tool_x))
                decoded = lm.quat_mul(tool, rotvec_quat(x[:, OBS_SLICES["stage_target_rotvec_err"]]))
                stage_error = lm.axis_angle_from_quat(lm.quat_mul(lm.quat_conjugate(stage), decoded)).norm()
                frame_errors.append([float(error), float(stage_error)])
                target, contact = policy(x, contact)
                targets.append(target[0].numpy().copy())
                contact_trace.append(bool(contact[0]))
                delta = (target[:, :6] - x[:, :6]) / MAX_LEAD
                torch._assert_async((delta.abs() <= 1.00001).all(), "teacher target exceeds maximum joint lead")
                grip = torch.where(target[:, 6:] > 0., 1., -1.)
                obs, _, dead, timeout, _ = env.step(torch.cat((delta, grip), dim=1))
                physical.append(env.trace[0].numpy().copy())
                hold.append(env.hold_trace[0].numpy().copy())
                commands.append(env.executed_cmd[0].numpy().copy())
                if bool(dead[0] | timeout[0]):
                    break
            trace, hold_substeps = np.concatenate(physical), np.concatenate(hold)
            stem = f"{label}-{row['seed']}"
            trace_path = samples_dir / f"{stem}.npz"
            np.savez_compressed(trace_path, physical=trace, columns=FIELDS, observations=inputs,
                                joint_targets=targets, commands=commands, in_contact_skill=contact_trace,
                                hinge_hold_substeps=hold_substeps, frame_error_rad=frame_errors)
            over = np.abs(trace[:, 7:]) > SPEED_LIMIT
            handoffs = np.flatnonzero(np.diff(np.r_[False, contact_trace].astype(int)) == 1)
            command_jump = np.abs(np.diff(np.asarray(commands)[:, :6], axis=0)).max(axis=1)
            result = dict(**row, **score(trace), physics_ticks=len(trace), control_steps=len(commands),
                          max_consecutive_open_substeps=int(hold_substeps.max()),
                          overspeed_substeps=int(over.any(axis=1).sum()), overspeed_joint_samples=int(over.sum()),
                          contact_handoff_steps=handoffs.tolist(),
                          max_arm_command_step_rad=float(command_jump.max(initial=0.)),
                          max_handoff_command_step_rad=float(command_jump[handoffs[handoffs > 0] - 1].max(initial=0.)),
                          max_frame_error_rad=float(np.max(frame_errors)), trace=str(trace_path.relative_to(output)))
            results.append(result)
            print(label, result, flush=True)
        peaks = [x["max_single_finger_n"] for x in results]
        summaries[label] = dict(backend="CPU PhysX", checkpoint=checkpoint.name, physics_dr=randomize,
                                action_max_lead_rad=MAX_LEAD, obs_dim=OBS_DIM, trials=len(results),
                                reached=sum(x["reached_knob"] for x in results),
                                grasped=sum(x["grasped_knob"] for x in results),
                                unlocked=sum(x["unlocked_latch"] for x in results),
                                successes=sum(x["opened_door"] for x in results),
                                success_rate=sum(x["opened_door"] for x in results) / len(results),
                                max_single_finger_n=max(peaks), median_peak_single_finger_n=float(np.median(peaks)),
                                max_frame_error_rad=max(x["max_frame_error_rad"] for x in results),
                                overspeed_trials=sum(x["overspeed_substeps"] > 0 for x in results),
                                overspeed_substeps=sum(x["overspeed_substeps"] for x in results), episodes=results)
        write_json(output / f"{label}.json", summaries[label])
    return summaries


def preflight_cpu(output, actor_path):
    from .rl_env import CLEAR_DEG, OBS_SLICES, lm

    checkpoint = output / "preflight_teacher.pt"
    export_teacher(torch.jit.load(str(actor_path), map_location="cpu"), checkpoint)
    stations = ((0., 0., 0.), (-.02, .02, -4.), (.02, -.02, 4.))
    suites = [("preflight", False, [dict(seed=index, station=station) for index, station in enumerate(stations)])]
    env = make_env(1, "cpu", False)
    try:
        report = eval_cpu_checkpoint(env, checkpoint, output, suites, max_steps=300)["preflight"]
    finally:
        env.close()
    if report["successes"] != 3 or report["overspeed_trials"] or report["max_frame_error_rad"] > 1e-5:
        raise RuntimeError(f"CPU preflight failed: {output / 'preflight.json'}")
    policy = torch.jit.load(str(checkpoint), map_location="cpu").eval()
    with torch.inference_mode():
        for episode in report["episodes"]:
            with np.load(output / episode["trace"]) as trace:
                handoff, = episode["contact_handoff_steps"]
                obs = torch.from_numpy(trace["observations"][handoff:handoff + 1])
            joint_target, active = policy(obs, torch.tensor([False]))
            assert active.item() and joint_target[0, 6] == 0.
            ray = lm.quat_apply(policy.grasp_frame(obs), obs.new_tensor([[1., 0., 0.]]))
            obs[:, 14:17] -= .06 * ray
            obs[:, OBS_SLICES["knob_rel_tcp"]] += .06 * ray
            recover, active = policy(obs, active)
            assert not active.item() and recover[0, 6] == OPEN
            torch.testing.assert_close(recover, policy(obs, torch.tensor([False]))[0], rtol=0., atol=0.)
            obs[:, OBS_SLICES["door_state"].start] = np.deg2rad(CLEAR_DEG + 1.)
            assert not policy(obs, active)[1].item()
    report["dagger_detachment_recovery_verified"] = True
    write_json(output / "preflight.json", report)


def eval_teacher_cpu(output, actor_path):
    from .rl_env import EPISODE_STEPS, MAX_LEAD, OBS_DIM, OBS_GROUPS

    report = json.loads((actor_path.parent / "link4_dr.json").read_text())
    if not report["passed"]:
        raise ValueError("Link 4 DR must pass the held-out GPU gate before CPU acceptance")
    checkpoint = output / "best_teacher.pt"
    export_teacher(torch.jit.load(str(actor_path), map_location="cpu"), checkpoint)
    suites = []
    for label, randomize, path in (("eval_unseen", False, ROOT / "configs/workcell/unseen.json"),
                                   ("eval_dr_unseen", True, UNSEEN_PATH)):
        suites.append((label, randomize, load_trials(path, randomize=randomize)))
    env = make_env(1, "cpu", False)
    try:
        summaries = eval_cpu_checkpoint(env, checkpoint, output, suites, max_steps=EPISODE_STEPS)
    finally:
        env.close()

    nominal, dr = (summaries[label] for label in ("eval_unseen", "eval_dr_unseen"))
    passed = nominal["successes"] >= 9 and dr["successes"] >= 8 and all(
        summary["overspeed_trials"] == 0 and summary["max_frame_error_rad"] <= 1e-5 for summary in summaries.values())
    phase_metrics = {phase: {key: value for key, value in metrics.items() if key != "episodes"}
                     for phase, metrics in report["phases"].items()}
    write_json(output / "best_teacher.json", dict(teacher_type="hybrid_dls_ik_rl_pull_dr", checkpoint=checkpoint.name,
               obs_dim=OBS_DIM, obs_groups=OBS_GROUPS, max_lead=MAX_LEAD, cpu_gates_passed=passed,
               link4_dr_metrics=dict(iterations=report["iterations"], seed=report["seed"],
                                     validation_source=report["validation_source"], phases=phase_metrics),
               interface=f"(obs[N,{OBS_DIM}], in_contact_skill[N]) -> (joint_target[N,7], next_in_contact_skill[N])",
               episode_init="Initialize in_contact_skill to false and feed back next_in_contact_skill at each tick."))
    if not passed:
        raise RuntimeError(f"CPU PhysX gates failed: nominal {nominal['successes']}/10, DR {dr['successes']}/10")


def eval_frozen_trials_cpu(output, checkpoint, trials_path, label):
    from .rl_env import EPISODE_STEPS

    rows = load_trials(trials_path, randomize=True)
    env = make_env(1, "cpu", False)
    try:
        eval_cpu_checkpoint(env, checkpoint, output, [(label, True, rows)], max_steps=EPISODE_STEPS)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fk", "rsi", "probe", "train", "preflight", "eval", "eval-trials"])
    parser.add_argument("--output", type=Path, default=OUTPUT / "teacher")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--actor", type=Path)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--trials", type=Path)
    parser.add_argument("--label", default="eval_dr_blind")
    parser.add_argument("--rsi-dir", type=Path, default=OUTPUT / "teacher")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--save-interval", type=int, default=10)
    args = parser.parse_args()
    if not (min(args.num_envs, args.save_interval) > 0 and 0 <= args.seed < 2**32 - 1):
        parser.error("Invalid count or seed")
    if args.mode == "train" and args.num_envs < 2 * VAL_RESETS:
        parser.error(f"Link 4 requires at least {2 * VAL_RESETS} environments for simultaneous validation")
    if args.mode in ("preflight", "eval") and args.actor is None:
        parser.error(f"{args.mode} requires --actor")
    if args.mode == "eval-trials" and (args.checkpoint is None or args.trials is None):
        parser.error("eval-trials requires --checkpoint and --trials")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "rsi":
        extract_rsi(args.data, args.output)
        return
    version = importlib.metadata.version("rsl-rl-lib")
    if version != RSL_VERSION:
        raise RuntimeError(f"Expected rsl-rl-lib {RSL_VERSION}, got {version}")
    torch.set_num_threads(4)
    from isaaclab.app import AppLauncher

    device = "cuda:0" if args.mode in ("probe", "train") else "cpu"
    app = AppLauncher(headless=True, enable_cameras=False, device=device).app
    try:
        if args.mode == "fk":
            reconstruct(args.data, args.output)
        elif args.mode == "probe":
            probe(args.output)
        elif args.mode == "train":
            train(args, args.output)
        elif args.mode == "preflight":
            preflight_cpu(args.output, args.actor)
        elif args.mode == "eval-trials":
            eval_frozen_trials_cpu(args.output, args.checkpoint, args.trials, args.label)
        else:
            eval_teacher_cpu(args.output, args.actor)
    finally:
        failure = sys.exception()
        if failure is not None:
            traceback.print_exception(failure)
        app.close(exit_code=int(failure is not None))


if __name__ == "__main__":
    main()
