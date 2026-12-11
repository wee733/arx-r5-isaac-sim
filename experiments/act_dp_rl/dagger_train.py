"""Serial probe, collect and train entry points for Online Visual DAgger."""
import argparse
from collections import Counter, deque
from dataclasses import dataclass
import json
from pathlib import Path
from time import monotonic, perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from door_sim.datagen.recording import write_json
from door_sim.eval.score import (
    GRASP_DISTANCE, GRASP_FORCE, HOLD_TICKS, MAX_CONTACT_FORCE_N, OPEN_DEG, SPEED_LIMIT,
    UNLOCK_DEG, UNLOCK_LATCH_M,
)
from .dagger_model import (
    EXEC_HORIZON, FREE_BITS, HISTORY, HORIZON, KL_WARMUP_FRAC, ResNet18_Weights, StudentSession,
    VisualStudent, append_state, cvae_kl_loss, load_student, predict_chunk, resize_views,
)
from .dr import (
    FRICTION_BUCKETS, KNOB_FINISHES, LIGHT_COLOR_RANGE, LIGHT_RANGES, PANEL_LOOKS, PHYSICS_RANGES,
    STATION_LIMIT, reset_dr_batch,
)

COLLECT_ENVS = 4
TRACKING_SCALE_FLOOR = 0.05
MAX_TAKEOVER_RATIO = 0.15
_HIST_OFFSETS = np.arange(HISTORY - 1, -1, -1)
_HORIZON_OFFSETS = np.arange(HORIZON)
# Collection mode, directory, round index, seed, episode count.
COLLECTIONS = {
    "0": ("teacher", "round-0b", 0, 5064, 64),
    "0c": ("teacher", "round-0c", 0, 5096, 64),
    "1": ("takeover", "round-1", 1, 5100, 32),
    "2": ("takeover", "round-2", 2, 5200, 32),
}


@dataclass(frozen=True)
class TrainSpec:
    round_index: int
    steps: int
    clean_folders: tuple[str, ...]
    recovery_folders: tuple[str, ...]
    warm_start: str | None
    head_lr: float
    backbone_lr: float
    min_batch: int
    require_seed_round0: bool = False


TRAIN_ROUNDS = {
    "0": TrainSpec(0, 12000, ("round-0b",), (), None, 1e-4, 2e-5, 1),
    "1": TrainSpec(1, 3000, ("round-0b",), ("round-1",), "student-v0.pt", 5e-5, 1e-5, 4),
    "2": TrainSpec(2, 3000, ("round-0b",), ("round-1", "round-2"), "student-v1.pt", 5e-5, 1e-5, 4),
    "3": TrainSpec(3, 16000, ("round-0b", "round-0c"), ("round-1", "round-2"), None, 1e-4, 2e-5, 2, True),
}


def is_recovered_open(row):
    return (row["reached_knob"] and row["grasped_knob"]
            and row["unlocked_latch"] and row["longest_open_s"] >= HOLD_TICKS / 120.)


def camera_probe(output, *, baseline):
    from door_sim.env.workcell import Workcell
    from .dagger_scene import RandomizedWorkcell

    count = 1 if baseline else COLLECT_ENVS
    cell = Workcell(count, 201) if baseline else RandomizedWorkcell(count, 201)
    try:
        cell.reset(201, np.zeros((count, 3)))
        rgb = np.stack(cell.images())
        brightness = []
        start = monotonic()
        joint = cell.q()
        for _ in range(300):
            cell.step(joint)
            brightness.append(np.stack(cell.images()).mean(axis=(2, 3, 4)) / 255.)
        means = np.mean(brightness, axis=0)
        if baseline:
            np.savez_compressed(output / "camera_baseline.npz", brightness=means, images=rgb)
            print(means, flush=True)
            return

        reference = np.load(output / "camera_baseline.npz")["brightness"]
        difference = np.abs(means - reference)
        at_rest = np.stack(cell.images())
        cell.variants(PANEL_LOOKS, [KNOB_FINISHES[0]] * count)
        cell.reset(201, np.zeros((count, 3)))
        panel = np.stack(cell.images())
        cell.variants(PANEL_LOOKS, KNOB_FINISHES)
        cell.reset(201, np.zeros((count, 3)))
        knobs = np.stack(cell.images())
        cell.lighting(1.40, [1., .85, .80], 35., 75.)
        for source in cell.lights:
            source.GetColorTemperatureAttr().Set(4300.)
        light = np.stack(cell.images())
        changes = {}
        for key, before, after in (("panel_look", at_rest, panel), ("knob_finish", panel, knobs),
                                   ("lighting", knobs, light)):
            changes[key] = (np.abs(before.astype(np.float32) - after).mean(axis=(2, 3, 4)) / 255.).tolist()
        receipt = dict(control_steps=300, simulated_seconds=10, wall_seconds=monotonic() - start,
                       brightness_reference=reference.tolist(), brightness_collector=means.tolist(),
                       absolute_mean_difference=difference.tolist(), mean_absolute_image_change=changes)
        write_json(output / "camera_probe.json", receipt)
        np.savez_compressed(output / "camera_probe_frames.npz", nominal=at_rest, panel=panel, knob=knobs, lighting=light)
        print(receipt, flush=True)
        assert difference.max() < 3. / 255., "camera mean brightness differs from Workcell(1)"
        for name, change in changes.items():
            assert np.max(change) > .0001, f"{name} did not change the camera image"
        write_json(output / "camera_pass.json", receipt)
    finally:
        cell.env.close()


def sample_batch(rng, count):
    limit = np.asarray(STATION_LIMIT)
    bounds = np.asarray(tuple(PHYSICS_RANGES.values()))
    physics = rng.uniform(*bounds.T, size=(count, len(bounds)))
    physics[:, 5] = rng.choice(FRICTION_BUCKETS, count)
    return dict(station=rng.uniform(-limit, limit, size=(count, 3)).tolist(),
                physics=physics.tolist(),
                panel_look=rng.choice(PANEL_LOOKS, count).tolist(),
                knob_finish=rng.choice(KNOB_FINISHES, count).tolist(),
                lighting=dict(**{key: float(rng.uniform(*bounds)) for key, bounds in LIGHT_RANGES.items()},
                              light_color_rgb=rng.uniform(*LIGHT_COLOR_RANGE, size=3).tolist()))


def teacher_reference(output, teacher_path):
    """M2's reference environment at the same randomized reset as collector env_0."""
    from .rl_env import MAX_LEAD, DoorTeacherEnv

    setup = sample_batch(np.random.default_rng(4800), COLLECT_ENVS)
    env = DoorTeacherEnv(COLLECT_ENVS, 4800, "cpu", randomize=False)
    teacher = torch.jit.load(str(teacher_path), map_location="cpu").eval()
    try:
        env.stations[:] = env.tensor(setup["station"])
        env.physics[:] = env.tensor(setup["physics"])
        observations, _ = env.reset(seed=4800)
        inputs = []
        contact = torch.zeros(COLLECT_ENVS, dtype=torch.bool)
        with torch.inference_mode():
            for _ in range(16):
                obs = observations["policy"]
                inputs.append(obs.numpy().copy())
                target, contact = teacher(obs, contact)
                delta = (target[:, :6] - obs[:, :6]) / MAX_LEAD
                grip = torch.where(target[:, 6:] > 0, 1., -1.)
                observations, _, _, _, _ = env.step(torch.cat((delta, grip), dim=1))
        np.save(output / "teacher_reference.npy", np.asarray(inputs), allow_pickle=False)
    finally:
        env.close()


def reset_batch(cell, batch, seed):
    light = batch["lighting"]
    reset_dr_batch(
        cell, batch["panel_look"], batch["knob_finish"],
        light["light_intensity_scale"], light["light_color_rgb"],
        light["light_elevation_deg"], light["light_azimuth_deg"],
        seed, batch["station"], batch["physics"],
    )


class Takeover:
    def __init__(self, switch_step):
        self.switch_step = switch_step
        self.near_ticks = -1
        self.best = np.zeros(3)
        self.reference = np.zeros(3)

    def reason(self, step, trace, grasp_seen, valid_grasp):
        if step >= self.switch_step:
            return "uniform"
        hinge, handle, _, _, _, distance = trace[-1, :6]
        if grasp_seen and not valid_grasp and hinge < 3.:
            return "grasp_lost"
        if trace[:, 3:5].max() > 250.:
            return "high_force"
        if distance >= .04 or hinge >= 3.:
            self.near_ticks = -1
            return ""
        progress = np.array([-distance, handle, hinge])
        if self.near_ticks == -1:
            self.best = progress
            self.reference = progress
            self.near_ticks = 0
        self.best = np.maximum(self.best, progress)
        if np.any(self.best - self.reference >= [.002, 2., 1.]):
            self.reference = self.best
            self.near_ticks = 0
        else:
            self.near_ticks += 1
        return "stall" if self.near_ticks >= 15 else ""


@torch.inference_mode()
def rollout(cell, teacher, student, switch_steps, *, record, parity, exec_horizon=EXEC_HORIZON):
    from door_sim.eval.ensemble import TemporalEnsemble
    from door_sim.eval.score import score
    from door_sim.rpc.policy import validate_chunk
    from .rl_env import EPISODE_STEPS, MAX_LEAD

    n = COLLECT_ENVS
    contact = torch.zeros(n, dtype=torch.bool)
    traces = [[] for _ in range(n)]
    buffers = [dict(rgb=[], state=[], target=[], issued_joint=[], teacher_control=[], physical=[])
               for _ in range(n)]
    hold = np.zeros(n, dtype=np.int32)
    peak = np.zeros(n, dtype=np.int32)
    reached = np.zeros(n, dtype=bool)
    grasped = np.zeros(n, dtype=bool)
    unlocked = np.zeros(n, dtype=bool)
    active = np.ones(n, dtype=bool)
    teacher_control = np.full(n, student is None, dtype=bool)
    starts = np.full(n, -1 if student is not None else 0)
    reasons = ["never" if student is not None else "teacher"] * n
    if student is not None:
        triggers = [Takeover(t) for t in switch_steps]
        histories = [deque(maxlen=HISTORY) for _ in range(n)]
        ensembles = [TemporalEnsemble() for _ in range(n)]
    privilege, backend_error = [], []
    for step in range(EPISODE_STEPS):
        obs = cell.observe()
        state = obs["state"]
        obs54 = cell.teacher_obs(state)
        previous_contact = contact
        target, contact = teacher(obs54, previous_contact)
        assert target.shape == (n, 7) and torch.isfinite(target).all(), "invalid teacher target"
        assert (torch.abs(target[:, :6] - obs54[:, :6]) <= MAX_LEAD + 1e-6).all(), "teacher exceeds max lead"
        if parity is not None and step < 16:
            gpu_target, gpu_contact = parity(obs54.cuda(), previous_contact.cuda())
            privilege.append(obs54.numpy().copy())
            backend_error.append((target - gpu_target.cpu()).abs().max().item())
            torch.testing.assert_close(contact, gpu_contact.cpu())

        label = target.numpy()
        joint = label.copy()
        active_ids = np.flatnonzero(active)
        pixels = None
        if record:
            resized = resize_views(obs["wrist_rgb"][active_ids], obs["ego_rgb"][active_ids])
            pixels = dict(zip(active_ids.tolist(), resized, strict=True))
        if student is not None:
            history = np.stack([append_state(h, s) for h, s in zip(histories, state, strict=True)])
            if step:
                for i in np.flatnonzero(active & ~teacher_control):
                    reason = triggers[i].reason(step, trace[i], cell.grasp_seen[i], cell.valid_grasp[i])
                    if reason:
                        starts[i], reasons[i], teacher_control[i] = step, reason, True
            roll_in = np.flatnonzero(active & ~teacher_control)
            if roll_in.size:
                if pixels is not None:
                    student_pixels = np.stack([pixels[i] for i in roll_in])
                else:
                    student_pixels = resize_views(obs["wrist_rgb"][roll_in], obs["ego_rgb"][roll_in])
                chunks = predict_chunk(student, "cuda:0", student_pixels, history[roll_in])
                for j, i in enumerate(roll_in):
                    joint[i] = ensembles[i].action(validate_chunk(chunks[j, :exec_horizon]))

        joint[~active] = obs["q_meas"][~active]
        trace = cell.step(joint)
        executed = cell.last
        cell.update_teacher(trace, executed)
        for i in active_ids:
            traces[i].extend(trace[i])
            if record:
                values = (pixels[i], state[i], label[i], executed[i], teacher_control[i], trace[i])
                for samples, value in zip(buffers[i].values(), values, strict=True):
                    samples.append(value)
        reached |= (trace[:, :, 5] <= GRASP_DISTANCE).any(axis=1)
        grasped |= (trace[:, :, 3:5].min(axis=2) >= GRASP_FORCE).any(axis=1)
        unlocked |= ((trace[:, :, 1] >= UNLOCK_DEG) & (trace[:, :, 2] >= UNLOCK_LATCH_M)).any(axis=1)
        for angle in trace[:, :, 0].T:
            hold = np.where(angle >= OPEN_DEG, hold + 1, 0)
            peak = np.maximum(peak, hold)
        milestones = reached & grasped & unlocked
        active &= (np.abs(trace[:, :, 7:]).max(axis=(1, 2)) <= SPEED_LIMIT) & (~milestones | (peak < HOLD_TICKS))
        if not active.any():
            break

    outcomes = []
    for i, samples in enumerate(traces):
        physical = np.asarray(samples)
        frames = len(physical) // 4
        result = dict(score(physical), frames=frames)
        if record:
            start = frames if starts[i] < 0 else int(starts[i])
            suffix_frames = frames - start
            suffix = physical[start * 4:]
            max_force = float(suffix[:, 3:5].max()) if suffix_frames else None
            peak_vel = float(np.abs(suffix[:, 7:]).max()) if suffix_frames else None
            accepted = (is_recovered_open(result) and suffix_frames >= 8
                        and max_force <= MAX_CONTACT_FORCE_N and peak_vel <= SPEED_LIMIT)
            result.update(handover_step=start, handover_reason=reasons[i], suffix_frames=suffix_frames,
                          teacher_suffix_max_single_n=max_force, teacher_suffix_peak_vel=peak_vel,
                          accepted=accepted)
        outcomes.append(result)
    return outcomes, buffers, np.asarray(privilege), backend_error


def teacher_probe(output, teacher_path):
    from .dagger_scene import RandomizedWorkcell
    from .rl_env import OBS_SLICES

    assert (output / "camera_pass.json").is_file(), "camera probe has not passed"
    reference = np.load(output / "teacher_reference.npy", allow_pickle=False)
    rng = np.random.default_rng(4800)
    teacher = torch.jit.load(str(teacher_path), map_location="cpu").eval()
    gpu_teacher = torch.jit.load(str(teacher_path), map_location="cuda:0").eval()
    cell = RandomizedWorkcell(COLLECT_ENVS, 4800)
    episodes, device_error, observed = [], [], []
    try:
        for seed in range(4800, 4804):
            batch = sample_batch(rng, COLLECT_ENVS)
            reset_batch(cell, batch, seed)
            outcomes, _, privilege, errors = rollout(cell, teacher, None, (), record=False, parity=gpu_teacher)
            observed.append(privilege)
            device_error.extend(errors)
            episodes.extend(outcomes)
            print(seed, [x["opened_door"] for x in outcomes], flush=True)
    finally:
        cell.env.close()
    error = np.abs(observed[0] - reference)
    scorecard = dict(episodes=episodes, successes=sum(x["opened_door"] for x in episodes),
                     max_target_cpu_gpu_error_rad=max(device_error),
                     reset_observation_max_abs_error=float(error[0].max()),
                     first_16_observation_errors={k: float(error[:, :, v].max()) for k, v in OBS_SLICES.items()})
    np.savez_compressed(output / "teacher_probe_observations.npz", collector=observed, m2_cpu_reference=reference)
    write_json(output / "teacher_probe.json", scorecard)
    assert error[0].max() < 1e-4, "collector reset observation is misaligned with M2"
    assert max(device_error) < 1e-4, "teacher targets disagree between CPU and GPU"
    assert scorecard["successes"] / len(episodes) >= .85, "collector teacher success below 85%"
    write_json(output / "teacher_pass.json", scorecard)


def save_episode(path, buffer):
    import h5py

    with h5py.File(path, "x") as stream:
        for key, values in buffer.items():
            array = np.asarray(values)
            chunks = (min(8, len(array)), *array.shape[1:])
            stream.create_dataset(key, data=array, chunks=chunks, compression="lzf")


def require_probes(probes_dir):
    for name in ("camera_pass.json", "teacher_pass.json"):
        path = probes_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"missing prerequisite {path}")


def collect(output, teacher_path, round_name, mode, *, resume):
    from .dagger_scene import RandomizedWorkcell

    _, folder, round_index, seed, count = COLLECTIONS[round_name]
    out = output / folder
    roll_in_checkpoint = f"student-v{round_index - 1}.pt" if mode == "takeover" else None
    exec_horizon = EXEC_HORIZON if mode == "takeover" else None
    rng = np.random.default_rng(seed)
    switches = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    episodes = []
    if resume:
        receipt = json.loads((out / "collection.json").read_text())
        episodes = receipt["episodes"]
        if (receipt["round"], receipt["mode"], receipt["seed"], receipt["expected_episodes"]) != (
                round_index, mode, seed, count) or not 0 < len(episodes) < count or len(episodes) % COLLECT_ENVS:
            raise ValueError(f"cannot resume {out}: invalid partial collection receipt")
        if mode == "takeover" and (receipt["roll_in_checkpoint"], receipt["exec_horizon"]) != (
                roll_in_checkpoint, exec_horizon):
            raise ValueError(f"cannot resume {out}: student execution settings differ from the committed receipt")
        if {path.name for path in out.glob("episode-*.h5")} != {row["file"] for row in episodes}:
            raise ValueError(f"cannot resume {out}: episode files differ from the committed receipt")
    teacher = torch.jit.load(str(teacher_path), map_location="cpu").eval()
    student = load_student(output / roll_in_checkpoint, "cuda:0") if mode == "takeover" else None
    if not resume:
        out.mkdir()
    cell = RandomizedWorkcell(COLLECT_ENVS, seed)
    try:
        for start in range(0, count, COLLECT_ENVS):
            batch = sample_batch(rng, COLLECT_ENVS)
            switch_steps = switches.integers(25, 196, size=COLLECT_ENVS) if mode == "takeover" else ()
            if start < len(episodes):
                # Reproduce the DR and switch draws of each committed batch without rerunning it.
                for i, row in enumerate(episodes[start:start + COLLECT_ENVS]):
                    if (row["reset_seed"] != seed + start or row["environment"] != i
                            or any(row[key] != batch[key][i] for key in ("station", "physics", "panel_look", "knob_finish"))
                            or row["lighting"] != batch["lighting"]
                            or mode == "takeover" and row["scheduled_switch_step"] != switch_steps[i]):
                        raise ValueError(f"cannot resume {out}: randomization differs at episode {start + i}")
                continue
            reset_batch(cell, batch, seed + start)
            outcomes, data, _, _ = rollout(cell, teacher, student, switch_steps, record=True, parity=None)
            for i, (result, buffer) in enumerate(zip(outcomes, data, strict=True)):
                name = f"episode-{start + i:03d}.h5"
                save_episode(out / name, buffer)
                entry = dict(result, file=name, reset_seed=seed + start, environment=i,
                             station=batch["station"][i], physics=batch["physics"][i],
                             panel_look=batch["panel_look"][i], knob_finish=batch["knob_finish"][i],
                             lighting=batch["lighting"], teacher_frames=int(np.sum(buffer["teacher_control"])))
                if mode == "takeover":
                    entry["scheduled_switch_step"] = int(switch_steps[i])
                episodes.append(entry)
            accepted = sum(row["accepted"] for row in episodes)
            successes = sum(row["opened_door"] for row in episodes)
            reasons = dict(Counter(row["handover_reason"] for row in episodes))
            write_json(out / "collection.json", dict(round=round_index, mode=mode, seed=seed, expected_episodes=count,
                                                     roll_in_checkpoint=roll_in_checkpoint, exec_horizon=exec_horizon,
                                                     episodes=episodes, successes=successes, accepted=accepted,
                                                     rejected=len(episodes) - accepted, handover_reasons=reasons))
            print(f"{out.name} {len(episodes)}/{count}, opened {successes}, accepted {accepted}, {reasons}", flush=True)
    finally:
        cell.env.close()


@dataclass
class Episode:
    rgb: np.ndarray
    state: np.ndarray
    issued_joint: np.ndarray
    start: int
    rgb_offset: int = 0

    def fill_window(self, anchor, rgb_dst, history_dst, action_dst, pad_dst):
        length = len(self.state)
        rgb_dst[...] = self.rgb[anchor - self.rgb_offset]
        history_dst[...] = self.state[np.maximum(anchor - _HIST_OFFSETS, 0)]
        future = anchor + _HORIZON_OFFSETS
        pad_dst[...] = future >= length
        issued = self.issued_joint[np.minimum(future, length - 1)]
        np.subtract(issued[:, :6], self.state[anchor, :6], out=action_dst[:, :6])
        action_dst[:, 6] = issued[:, 6] > 0.

    def window(self, anchor):
        rgb = np.empty_like(self.rgb[0])
        history = np.empty((HISTORY, 20), dtype=np.float32)
        actions = np.empty((HORIZON, 7), dtype=np.float32)
        pad = np.empty((HORIZON,), dtype=bool)
        self.fill_window(anchor, rgb, history, actions, pad)
        return rgb, history, actions, pad


class SamplePool:
    def __init__(self, episodes):
        self.episodes = episodes
        weights = np.array([len(ep.state) - ep.start for ep in episodes], dtype=np.float64)
        self.probs = weights / weights.sum()

    def fill(self, count, rng, dsts, offset=0):
        rgb_buf, hist_buf, act_buf, pad_buf = dsts
        for slot, i in enumerate(rng.choice(len(self.episodes), size=count, p=self.probs), start=offset):
            ep = self.episodes[int(i)]
            anchor = int(rng.integers(ep.start, len(ep.state)))
            ep.fill_window(anchor, rgb_buf[slot], hist_buf[slot], act_buf[slot], pad_buf[slot])


def load_pool(folders, *, takeover):
    import h5py
    from door_sim.env.contract import OPEN, finite

    pool, counts = [], {}
    for folder in folders:
        receipt = json.loads((folder / "collection.json").read_text())
        rows = receipt["episodes"]
        if len(rows) != receipt["expected_episodes"] or not rows:
            raise ValueError(f"incomplete collection {folder}")
        seen = set()
        admitted = 0
        for row in rows:
            clean = (row["opened_door"] and row["max_single_finger_n"] <= MAX_CONTACT_FORCE_N
                     and row["peak_joint_vel_rad_s"] <= SPEED_LIMIT)
            if not (row["accepted"] if takeover else clean):
                continue
            path = folder / row["file"]
            if path in seen:
                raise ValueError(f"duplicate episode {path}")
            seen.add(path)
            frames = row["frames"]
            start = row["handover_step"] if takeover else 0
            with h5py.File(path, "r") as stream:
                state = finite(stream["state"][:], f"{path} state")
                issued = finite(stream["issued_joint"][:], f"{path} issued_joint")
                if (state.shape != (frames, 20) or issued.shape != (frames, 7)
                        or not np.isin(issued[:, 6], np.array([0., OPEN], dtype=issued.dtype)).all()):
                    raise ValueError(f"invalid state or issued joint commands in {path}")
                if takeover:
                    control = stream["teacher_control"][:]
                    if (not 0 <= start <= frames - 8 or not is_recovered_open(row)
                            or row["suffix_frames"] != frames - start
                            or not 0. <= row["teacher_suffix_max_single_n"] <= MAX_CONTACT_FORCE_N
                            or not 0. <= row["teacher_suffix_peak_vel"] <= SPEED_LIMIT
                            or not np.array_equal(control, np.arange(frames) >= start)
                            or not np.allclose(issued[start:], stream["target"][start:], rtol=0., atol=1e-5)):
                        raise ValueError(f"inconsistent teacher-executed suffix in {path}")
                rgb = stream["rgb"]
                if not 0 <= start < frames or rgb.dtype != np.uint8 or rgb.shape != (frames, 2, 224, 224, 3):
                    raise ValueError(f"invalid frames or RGB in {path}")
                rgb_slice = rgb[start:] if takeover else rgb[:]
                pool.append(Episode(rgb_slice, state.astype(np.float32, copy=False),
                                    issued.astype(np.float32, copy=False), start, start if takeover else 0))
            admitted += 1
        counts[folder.name] = dict(episodes=len(rows), admitted=admitted)
        print(f"{folder.name}: loaded {admitted}/{len(rows)} episodes", flush=True)
    if not pool:
        raise ValueError(f"no eligible episodes in {folders}")
    return pool, counts


def normalize(model, clean, recovery=()):
    state_parts = [ep.state for ep in clean]
    state_parts.extend(ep.state[max(0, ep.start - HISTORY + 1):] for ep in recovery)
    states = np.concatenate(state_parts).astype(np.float64)
    state_mean = states.mean(axis=0)
    state_scale = np.maximum(np.sqrt(states.var(axis=0) + 1e-12), 1e-4)
    state_scale[7:13] = np.maximum(state_scale[7:13], TRACKING_SCALE_FLOOR)
    model.state_mean.copy_(torch.from_numpy(state_mean))
    model.state_scale.copy_(torch.from_numpy(state_scale))

    delta_mean = np.zeros((HORIZON, 6), dtype=np.float64)
    delta_scale = np.ones((HORIZON, 6), dtype=np.float64)
    for offset in range(HORIZON):
        chunks = [ep.issued_joint[offset:, :6] - ep.state[:len(ep.state) - offset, :6]
                  for ep in clean if len(ep.state) > offset]
        if not chunks:
            raise ValueError(f"no clean episodes longer than horizon offset {offset}")
        values = np.concatenate(chunks).astype(np.float64)
        delta_mean[offset] = values.mean(axis=0)
        delta_scale[offset] = np.maximum(np.sqrt(values.var(axis=0) + 1e-12), 1e-4)
    model.delta_mean.copy_(torch.from_numpy(delta_mean))
    model.delta_scale.copy_(torch.from_numpy(delta_scale))


def sample_windows(pool, count, rng):
    sampler = pool if isinstance(pool, SamplePool) else SamplePool(pool)
    for i in rng.choice(len(sampler.episodes), size=count, p=sampler.probs):
        episode = sampler.episodes[int(i)]
        yield episode.window(int(rng.integers(episode.start, len(episode.state))))


def train_step(model, optimizer, batch, kl_beta):
    rgb, history, actions, pad = batch
    arm = (actions[..., :6] - model.delta_mean) / model.delta_scale
    normalized = torch.cat((arm, actions[..., 6:]), dim=-1)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction, mu, logvar = model(rgb, history, normalized, pad)
        valid = ~pad
        count = valid.sum()
        l1 = F.l1_loss(prediction[..., :6].float(), arm, reduction="none").mean(-1)
        bce = F.binary_cross_entropy_with_logits(prediction[..., 6].float(), actions[..., 6], reduction="none")
        l1 = (l1 * valid).sum() / count
        bce = (bce * valid).sum() / count
        kl, kl_loss, active_dims = cvae_kl_loss(mu, logvar, FREE_BITS)
        loss = l1 + bce + kl_beta * kl_loss
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return torch.stack((loss.detach(), l1.detach(), bce.detach(), kl.detach(), active_dims.detach(), gradient_norm))


def train(output, round_name, seed_round0, steps, batch_size):
    from math import cos, pi

    spec = TRAIN_ROUNDS[round_name]
    round_index = spec.round_index
    folders = [*seed_round0, *(output / name for name in spec.clean_folders)]
    if len({folder.resolve() for folder in folders}) != len(folders):
        raise ValueError("duplicate clean collection directories")
    recovery_folders = [output / name for name in spec.recovery_folders]
    for folder in [*folders, *recovery_folders]:
        receipt = folder / "collection.json"
        if not receipt.is_file():
            raise FileNotFoundError(f"missing collection receipt {receipt}")
    clean, counts = load_pool(folders, takeover=False)
    recovery = []
    if recovery_folders:
        recovery, recovery_counts = load_pool(recovery_folders, takeover=True)
        counts.update(recovery_counts)
    seed = 5500 + round_index
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    training_receipt = output / "training.json"
    previous = []
    if training_receipt.is_file() and (spec.warm_start is not None or round_index > 0):
        previous = [row for row in json.loads(training_receipt.read_text())["rounds"]
                    if row["round"] < round_index]
    if spec.warm_start is None:
        model = VisualStudent(ResNet18_Weights.IMAGENET1K_V1)
        normalize(model, clean, recovery)
    else:
        model = load_student(output / spec.warm_start, "cuda:0")
    model = model.to(device="cuda:0", memory_format=torch.channels_last).train()
    late = list(model.late.parameters())
    late_ids = {id(p) for p in late}
    heads = [p for p in model.parameters() if p.requires_grad and id(p) not in late_ids]
    optimizer = torch.optim.AdamW([{"params": heads, "lr": spec.head_lr}, {"params": late, "lr": spec.backbone_lr}],
                                  weight_decay=1e-4)
    # CosineAnnealingLR accepts a single absolute floor. Scale each group to 10% of its own LR.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: .1 + .45 * (1. + cos(pi * step / steps)))
    clean_anchors = sum(len(ep.state) for ep in clean)
    takeover_anchors = sum(len(ep.state) - ep.start for ep in recovery)
    if recovery:
        ratio = min(MAX_TAKEOVER_RATIO, 2.0 * takeover_anchors / (clean_anchors + takeover_anchors))
        takeover_batch = max(1, min(batch_size - 1, round(batch_size * ratio)))
    else:
        takeover_batch = 0
    clean_batch = batch_size - takeover_batch
    clean_sampler = SamplePool(clean)
    recovery_sampler = SamplePool(recovery) if takeover_batch else None
    stage = dict(round=round_index, round_name=round_name, seed=seed, requested_steps=steps, batch_size=batch_size,
                 warm_start=spec.warm_start, head_lr=spec.head_lr, backbone_lr=spec.backbone_lr,
                 precision="bfloat16", weight_decay=1e-4, lr_floor_ratio=0.1, grad_clip=1.0,
                 free_bits=FREE_BITS, kl_warmup_frac=KL_WARMUP_FRAC,
                 clean_batch_size=clean_batch, takeover_batch_size=takeover_batch,
                 collections=counts, clean_episodes=len(clean), accepted_takeover_episodes=len(recovery),
                 clean_anchors=clean_anchors, takeover_anchors=takeover_anchors,
                 normalization={name: getattr(model, name).tolist()
                                for name in ("state_mean", "state_scale", "delta_mean", "delta_scale")},
                 curve=[])
    checkpoint = output / f"student-v{round_name}.pt"
    totals = torch.zeros(6, device="cuda:0")
    host_batch = (
        torch.empty((batch_size, 2, 224, 224, 3), dtype=torch.uint8, pin_memory=True),
        torch.empty((batch_size, HISTORY, 20), dtype=torch.float32, pin_memory=True),
        torch.empty((batch_size, HORIZON, 7), dtype=torch.float32, pin_memory=True),
        torch.empty((batch_size, HORIZON), dtype=torch.bool, pin_memory=True),
    )
    host_views = tuple(buf.numpy() for buf in host_batch)
    start = monotonic()
    last = 0
    warmup_steps = max(1, int(steps * KL_WARMUP_FRAC))
    for step in range(1, steps + 1):
        clean_sampler.fill(clean_batch, rng, host_views, offset=0)
        if recovery_sampler is not None:
            recovery_sampler.fill(takeover_batch, rng, host_views, offset=clean_batch)
        batch = [buf.to("cuda:0", non_blocking=True) for buf in host_batch]
        kl_beta = 1.0 if spec.warm_start else min(1.0, step / warmup_steps)
        totals += train_step(model, optimizer, batch, kl_beta)
        scheduler.step()
        if step % 100 == 0 or step == steps:
            values = (totals / (step - last)).tolist()
            metrics = dict(zip(("loss", "arm_l1", "grip_bce", "kl", "active_latent_dims", "gradient_norm"),
                               values, strict=True))
            metrics.update(step=step, seconds=monotonic() - start, learning_rates=scheduler.get_last_lr())
            stage["curve"].append(metrics)
            write_json(training_receipt, dict(rounds=[*previous, stage]))
            print(f"round {round_name} {step}/{steps}: {metrics}", flush=True)
            totals.zero_()
            last = step
    temporary = checkpoint.with_suffix(".writing")
    torch.save(dict(weights=model.state_dict(), round=round_index, step=steps), temporary)
    temporary.replace(checkpoint)


def benchmark_latency(output, checkpoint, samples):
    device = "cuda:0"
    model = load_student(checkpoint, device)
    rng = np.random.default_rng(5600)
    wrist, ego = rng.integers(256, size=(2, COLLECT_ENVS, 480, 640, 3), dtype=np.uint8)
    state = rng.normal(size=(COLLECT_ENVS, 20)).astype(np.float32)
    session = StudentSession(model, device)
    histories = [deque(maxlen=HISTORY) for _ in range(COLLECT_ENVS)]

    def collect_batch():
        pixels = resize_views(wrist, ego)
        history = np.stack([append_state(h, s) for h, s in zip(histories, state, strict=True)])
        return predict_chunk(model, device, pixels, history)[:, :EXEC_HORIZON]

    result = dict(checkpoint=checkpoint.name, device=torch.cuda.get_device_name(), exec_horizon=EXEC_HORIZON,
                  warmup=25, samples=samples)
    for batch, run in [(1, lambda: session(state[0], wrist[0], ego[0])), (COLLECT_ENVS, collect_batch)]:
        for _ in range(result["warmup"]):
            command = run()
        assert command.shape == ((EXEC_HORIZON, 7) if batch == 1 else (batch, EXEC_HORIZON, 7))
        assert command.dtype == np.float32 and np.isfinite(command).all()
        latencies = []
        for _ in range(samples):
            start = perf_counter()
            run()
            latencies.append(1000. * (perf_counter() - start))
        median, p95 = np.percentile(latencies, [50, 95])
        result[f"batch_{batch}"] = dict(p50_ms=float(median), p95_ms=float(p95))
    path = output / "latency.json"
    versions = json.loads(path.read_text())["versions"] if path.is_file() else {}
    versions[checkpoint.name] = result
    write_json(path, dict(result, versions=versions))
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("camera-reference", "camera-probe", "teacher-reference",
                                          "teacher-probe", "collect", "train", "benchmark-latency"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--round", choices=sorted(COLLECTIONS.keys() | TRAIN_ROUNDS.keys()))
    parser.add_argument("--mode", choices=("teacher", "takeover"))
    parser.add_argument("--probes-dir", type=Path)
    parser.add_argument("--resume", action="store_true", help="resume collection after the last committed vector batch")
    parser.add_argument("--seed-round0", type=Path, action="append", default=[],
                        help="additional clean teacher collection directory (repeatable)")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()
    if args.stage in ("collect", "train") and args.round is None:
        parser.error("--round is required for collect and train")
    if args.stage in ("teacher-reference", "teacher-probe", "collect") and args.teacher is None:
        parser.error("--teacher is required for teacher probes and collection")
    if args.stage == "collect":
        if args.round not in COLLECTIONS:
            parser.error(f"round {args.round} has no collection stage")
        mode, *_ = COLLECTIONS[args.round]
        if args.mode != mode:
            parser.error(f"--mode {mode} is required for round {args.round}")
        require_probes(args.output if args.probes_dir is None else args.probes_dir)
    if args.stage == "train":
        if args.round not in TRAIN_ROUNDS:
            parser.error(f"round {args.round} has no training stage")
        spec = TRAIN_ROUNDS[args.round]
        if spec.require_seed_round0 and not args.seed_round0:
            parser.error(f"round {args.round} requires --seed-round0 for the original clean teacher collection")
        if args.steps is not None and args.steps < 1:
            parser.error("--steps must be positive")
        if args.batch_size < spec.min_batch:
            parser.error(f"round {args.round} requires --batch-size >= {spec.min_batch}")
    if args.stage == "benchmark-latency" and (args.checkpoint is None or args.samples < 1):
        parser.error("benchmark-latency requires --checkpoint and positive --samples")

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    if args.stage == "train":
        steps = args.steps if args.steps is not None else TRAIN_ROUNDS[args.round].steps
        train(args.output, args.round, args.seed_round0, steps, args.batch_size)
        return
    if args.stage == "benchmark-latency":
        benchmark_latency(args.output, args.checkpoint, args.samples)
        return

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=args.stage != "teacher-reference", device="cpu").app
    try:
        if args.stage in ("camera-reference", "camera-probe"):
            camera_probe(args.output, baseline=args.stage == "camera-reference")
        elif args.stage == "teacher-reference":
            teacher_reference(args.output, args.teacher)
        elif args.stage == "teacher-probe":
            teacher_probe(args.output, args.teacher)
        else:
            collect(args.output, args.teacher, args.round, args.mode, resume=args.resume)
    finally:
        app.close()


if __name__ == "__main__":
    main()
