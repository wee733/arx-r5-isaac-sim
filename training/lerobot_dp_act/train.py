"""Train the same small ACT network on one audited geometry coverage condition."""

import argparse
import json
from pathlib import Path
import tempfile
import av
import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file
from training.lerobot_dp_act.act import HEIGHT, WIDTH, model, resize
from door_stack.data.auditor import file_digest
from door_stack.data.fingerprint import fingerprint
from .relative import relative_chunks, REPRESENTATION


def videos(path, relative, size, scratch):
    cache = np.lib.format.open_memmap(
        scratch, mode="w+", dtype="uint8", shape=(size, HEIGHT, WIDTH, 3)
    )
    with av.open(str(path / relative)) as container:
        count = 0
        for frame in container.decode(video=0):
            cache[count] = resize(frame.to_ndarray(format="rgb24"))
            count += 1
    if count != size:
        raise ValueError("video and numeric sequence lengths differ")
    return cache


def scale(values):
    average = values.mean(axis=0, dtype=np.float64).astype("float32")
    sigma = values.std(axis=0, dtype=np.float64).astype("float32")
    # Constant channels keep scale one, so an unchanged feature normalizes to zero.
    sigma[sigma < 1e-6] = 1
    return average, sigma


def train(args, scratch):
    info = json.loads((args.dataset / "meta/info.json").read_text())
    audit = json.loads((args.dataset / "meta/audit.json").read_text())
    if audit["split"] != "training":
        raise ValueError("training requires a training split")
    if info["fps"] not in (15, 30) or len(audit["episodes"]) != info["total_episodes"]:
        raise ValueError("unsupported control rate or missing lineage")
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)
    horizon = round(info["fps"] * 8 / 15)
    frames, episodes = [], []
    for i in range(info["total_episodes"]):
        context = dict(episode_chunk=i // 1000, episode_index=i)
        table = pq.read_table(args.dataset / info["data_path"].format(**context))
        x, y = [
            np.asarray(table[key].to_pylist(), dtype="float32")
            for key in ("observation.state", "action")
        ]
        frames.extend((i, j) for j in range(len(x)))
        images = {
            key: videos(
                args.dataset,
                info["video_path"].format(**context, video_key="observation.images." + key),
                len(y),
                scratch / f"{i}-{key}.npy",
            )
            for key in ("ego", "wrist")
        }
        relative, padded = relative_chunks(x, y, horizon)
        episodes.append((x, relative, padded, images))
    if args.frame_budget:
        chosen = rng.choice(len(frames), args.frame_budget, replace=False)
        frames = [frames[k] for k in chosen]
    selected = np.asarray(frames)
    states, targets = [], []
    for i, (state, relative, padded, _) in enumerate(episodes):
        anchors = selected[selected[:, 0] == i, 1]
        states.append(state[anchors])
        targets.append(relative[anchors][~padded[anchors]])
    state_mean, state_scale = scale(np.concatenate(states))
    action_mean, action_scale = scale(np.concatenate(targets))
    del states, targets
    network = model(horizon, args.device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_log = []
    for step in range(args.steps):
        state, labels, masks = [], [], []
        views = {"ego": [], "wrist": []}
        for k in rng.integers(len(frames), size=args.batch_size):
            i, j = frames[k]
            x, relative, padded, images = episodes[i]
            labels.append((relative[j] - action_mean) / action_scale)
            masks.append(padded[j])
            state.append((x[j] - state_mean) / state_scale)
            for key in views:
                views[key].append(images[key][j])
        batch = {
            "observation.state": torch.from_numpy(np.stack(state)).to(args.device),
            "action": torch.from_numpy(np.stack(labels)).to(args.device),
            "action_is_pad": torch.from_numpy(np.stack(masks)).to(args.device),
        }
        for key, images in views.items():
            batch["observation.images." + key] = (
                torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(args.device).float()
                / 255
            )
        optimizer.zero_grad(set_to_none=True)
        loss, _ = network(batch)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite ACT training loss")
        loss.backward()
        optimizer.step()
        if step % 50 == 0 or step + 1 == args.steps:
            loss_log.append(dict(step=step + 1, loss=float(loss.detach())))
            print(json.dumps(loss_log[-1], allow_nan=False), flush=True)
    save_file(network.cpu().state_dict(), args.output / "act.safetensors")
    sources = {
        e["source_sha256"]: {
            "source_id": e["source_id"],
            "station_offset": e["station_offset"],
            "recovery": e["recovery_frames"] > 0,
        }
        for e in audit["episodes"]
    }
    result = dict(
        action_representation=REPRESENTATION,
        training_sources=sources,
        weights_sha256=file_digest(args.output / "act.safetensors"),
        backend="lerobot_act",
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        lr_backbone=args.lr,
        optimizer="AdamW",
        horizon=horizon,
        fps=info["fps"],
        training_dataset_fingerprint=fingerprint(args.dataset),
        frames=len(frames),
        episodes=len(episodes),
        sources=len({e["source_id"] for e in audit["episodes"]}),
        loss=loss_log,
        state_mean=state_mean.tolist(),
        state_scale=state_scale.tolist(),
        action_mean=action_mean.tolist(),
        action_scale=action_scale.tolist(),
    )
    partial = args.output / "training.partial"
    partial.write_text(json.dumps(result, indent=2, allow_nan=False))
    partial.replace(args.output / "training.json")


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=8453)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument(
        "--frame-budget",
        type=int,
        help="number of distinct training step windows in a matched run",
    )
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if (
        min(a.steps, a.batch_size) <= 0
        or not 0 < a.lr < 1
        or (a.frame_budget is not None and a.frame_budget <= 0)
    ):
        p.error("invalid optimizer budget")
    a.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=a.output) as scratch:
        train(a, Path(scratch))


if __name__ == "__main__":
    main()
