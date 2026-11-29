"""Training-only visual action memory for closed-loop B2ARX residual correction."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def thumbnail(rgb):
    return np.asarray(Image.fromarray(rgb).convert('L').resize((24, 18), Image.Resampling.BOX))


def build(root, output):
    import av
    import pyarrow.parquet as pq
    lineage = [json.loads(l) for l in (root / 'meta/autodata_lineage.jsonl').read_text().splitlines()]
    if any(r['split'] != 'train' or r['source_id'] in ('G04', 'G05') for r in lineage):
        raise ValueError('The action memory must contain only training episodes')
    def episode(row):
        ep = row['episode_index']
        f = f'episode_{ep:06d}'
        tb = pq.read_table(root / 'data/chunk-000' / (f + '.parquet'),
                           columns=['action', 'observation.state', 'task_index'])
        actions = np.asarray(tb['action'].to_pylist(), dtype=np.float32)
        states = np.asarray(tb['observation.state'].to_pylist(), dtype=np.float32)
        if set(tb['task_index'].to_pylist()) != {7}:
            raise ValueError('Unexpected task in the B2ARX action memory')
        indices = np.arange(0, len(states) - 15, 3)
        result = dict(state=states[indices], action=actions[indices[:, None] + np.arange(16)],
                      episode=np.full(len(indices), ep), frame=indices)
        for key in ('wrist', 'ego'):
            path = root / f'videos/chunk-000/observation.images.{key}' / (f + '.mp4')
            frames = []
            with av.open(str(path)) as file:
                file.streams.video[0].thread_count = 1
                for i, frame in enumerate(file.decode(video=0)):
                    if i > indices[-1]:
                        break
                    if i % 3 == 0:
                        frames.append(thumbnail(frame.to_ndarray(format='rgb24')))
            result[key] = np.stack(frames)
            if len(frames) != len(indices):
                raise ValueError(f'Missing frames in {path}')
        return result
    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(episode, lineage))
    np.savez(output, **{key: np.concatenate([p[key] for p in parts]) for key in parts[0]})


class ActionMemory:
    """Each query retrieves fresh neighbors using RGB, proprioception and the VLA's proposed motion."""
    def __init__(self, path, weight):
        with np.load(path) as f:
            self.state = f['state']
            self.action = f['action']
            self.images = {k: f[k] for k in ('wrist', 'ego')}
        self.weight = weight

    def correct(self, images, state, predicted):
        s = self.state
        pos = np.sum(((s[:, :3] - state[:3]) / .026)**2, axis=1)
        rot = np.sum(((s[:, 3:6] - state[3:6]) / .13)**2, axis=1)
        grip = ((s[:, 6] - state[6]) / .004)**2
        joints = np.mean(((s[:, 7:] - state[7:]) / .12)**2, axis=1)
        score = pos + rot + grip + joints
        count = min(1200, len(score))
        indices = np.argpartition(score, count - 1)[:count]
        distance = score[indices]
        for key in self.images:
            residual = self.images[key][indices].astype(np.float32) - thumbnail(images[key])
            distance += np.mean(residual**2, axis=(1, 2)) / 9.**2
        # Resolve nearby visual states using the motion proposed by the trained VLA.
        candidates = self.action[indices]
        span = candidates[:, -1, :3] - candidates[:, 0, :3]
        distance += np.sum(((span - (predicted[-1, :3] - predicted[0, :3])) / .015)**2, axis=1)
        n = min(6, count)
        best = np.argpartition(distance, n - 1)[:n]
        probs = np.exp(-.5 * (distance[best] - distance[best].min()))
        probs /= probs.sum()
        targets = candidates[best]
        result = predicted.copy()
        for j in (0, 1, 2, 6):
            result[:, j] += self.weight * (probs @ targets[:, :, j] - result[:, j])
        for t in range(len(predicted)):
            base = Rotation.from_rotvec(predicted[t, 3:6].copy())
            corrections = (base.inv() * Rotation.from_rotvec(targets[:, t, 3:6].copy())).as_rotvec()
            result[t, 3:6] = (base * Rotation.from_rotvec(self.weight * (probs @ corrections))).as_rotvec()
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('training_root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.training_root, args.output)
