"""Supervised two-view movement primitives with proprioceptive phase tracking and GR00T feedback."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

KNOTS = 96
PHASES = 7


def visual_input(images):
    views = [np.asarray(Image.fromarray(images[k]).resize((40, 30), Image.Resampling.BOX),
                        dtype=np.float32).reshape(-1)/255 for k in ('ego', 'wrist')]
    return np.concatenate(views)


def bases(x, projection, offset):
    return np.r_[1., np.sqrt(2 / len(offset)) * np.cos(x @ projection + offset)]


def sample_curve(sequence, phase):
    rows, lengths = [], []
    for k in range(PHASES):
        idx = np.flatnonzero(phase == k)
        if not len(idx) or idx[-1] - idx[0] + 1 != len(idx):
            raise ValueError(f'Expected consecutive training frames in phase {k}')
        u = np.linspace(0, len(idx)-1, KNOTS)
        values = sequence[idx]
        rows.append(np.column_stack([np.interp(u, np.arange(len(values)), col) for col in values.T]))
        lengths.append(len(idx))
    return np.r_[lengths, np.stack(rows).ravel()]


def fit(roots, output, checkpoint=None, sensor_starts=None):
    import av
    import pyarrow.parquet as pq
    features = []
    if checkpoint:
        import torch
        from b2arx_eef_worker import load_groot
        torch.manual_seed(1729)
        predict = load_groot(str(checkpoint), features)
    xs, ys, origins = [], [], []
    for root in roots:
        rows = [json.loads(line) for line in (root/'meta/autodata_lineage.jsonl').read_text().splitlines()]
        for row in rows:
            if row['split'] != 'train' or row['source_id'] in ('G04', 'G05'):
                raise ValueError('Validation data cannot be used for fitting the trajectory head')
            if row.get('excluded_prefix_frames', 0):
                continue
            ep = row['episode_index']
            name = f'episode_{ep:06d}'
            images = {}
            for key in ('ego', 'wrist'):
                video = root/f'videos/chunk-000/observation.images.{key}'/(name+'.mp4')
                with av.open(str(video)) as file:
                    images[key] = next(file.decode(video=0)).to_ndarray(format='rgb24')
            tb = pq.read_table(root/'data/chunk-000'/(name+'.parquet'),
                               columns=['action','observation.state','annotation.human.stage_description','task_index'])
            if set(tb['task_index'].to_pylist()) != {7}:
                raise ValueError('Only the project whole-task instruction is supported')
            actions = np.asarray(tb['action'].to_pylist())
            states = np.asarray(tb['observation.state'].to_pylist())
            phase = np.asarray(tb['annotation.human.stage_description'])
            variants = [images]
            if sensor_starts:
                # Only a verified training seed can receive matching raw or deployment-calibration RGB.
                if row.get('data_kind') == 'expert_seed':
                    for prefix in ('', 'online-'):
                        paths = {k:sensor_starts/row['source_id']/(prefix+k+'.png') for k in images}
                        if all(v.is_file() for v in paths.values()):
                            variants.append({k:np.asarray(Image.open(v).convert('RGB')) for k,v in paths.items()})
                raw_variants = list(variants)
                for pair in raw_variants:
                    for gain in (.985, 1.015):
                        variants.append({k:np.clip(v.astype(np.float32)*gain, 0, 255).astype(np.uint8)
                                         for k,v in pair.items()})
            label = sample_curve(np.c_[actions, states], phase)
            for k, pair in enumerate(variants):
                if checkpoint:
                    features.clear()
                    with torch.inference_mode():
                        predict(pair, states[0].astype(np.float32))
                    xs.append(features[0])
                else:
                    xs.append(visual_input(pair))
                ys.append(label)
            origins.append((str(root), ep, row['source_id'], len(variants)))
    xs, ys = np.stack(xs), np.stack(ys)
    center = xs.mean(axis=0)
    rng = np.random.default_rng(29105)
    width = 0.12
    if checkpoint:
        from scipy.spatial.distance import pdist
        width = float(np.median(pdist(xs)) / np.sqrt(xs.shape[1]))
    projection = rng.normal(0, 1/(width*np.sqrt(len(center))), (len(center),512)).astype(np.float32)
    offset = rng.uniform(0, 2*np.pi, 512).astype(np.float32)
    features = np.stack([bases(x-center, projection, offset) for x in xs]).astype(np.float64)
    mean = ys.mean(axis=0)
    gram = features @ features.T
    weights = features.T @ np.linalg.solve(gram + .0003*np.eye(len(gram)), ys - mean)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, center=center, projection=projection, offset=offset, weights=weights.astype('float32'),
             mean=mean.astype('float32'), min_lengths=ys[:,:PHASES].min(axis=0), max_lengths=ys[:,:PHASES].max(axis=0))
    error = (features @ weights + mean - ys)[:,PHASES:].reshape(-1,KNOTS,20)
    output.with_suffix('.json').write_text(json.dumps(dict(training_episodes=origins, backbone_checkpoint=str(checkpoint) if checkpoint else None, views_fitted=len(xs), bandwidth=width, knots_per_phase=KNOTS,
            fitted_action_xyz_rmse_m=float(np.sqrt(np.mean(error[:,:,:3]**2)))), indent=2))


class TrajectoryHead:
    def __init__(self, path, executed_steps, vla_feedback=True, rate=1., residual_alpha=1.):
        with np.load(path) as f:
            self.params = dict(f)
        self.executed_steps = executed_steps
        self.vla_feedback = vla_feedback
        self.rate = rate
        self.residual_alpha = residual_alpha
        self.applied_residual = np.zeros(7,dtype=np.float32)
        self.curve = None
        self.cursor = 0

    def initialize(self, images, embedding):
        p = self.params
        condition = visual_input(images) if embedding is None else embedding
        features = bases(condition - p['center'], p['projection'], p['offset'])
        pred = p['mean'] + features @ p['weights']
        lengths = np.rint(np.clip(pred[:PHASES], p['min_lengths'], p['max_lengths'])).astype(int)
        parts = pred[PHASES:].reshape(PHASES, KNOTS, 20)
        curves = []
        for knots, n in zip(parts, lengths):
            u = np.linspace(0, KNOTS-1, n)
            curves.append(np.column_stack([np.interp(u, np.arange(KNOTS), col) for col in knots.T]))
        self.curve = np.concatenate(curves).astype(np.float32)

    def correct(self, images, state, proposed, embedding=None):
        if self.curve is None:
            self.initialize(images, embedding)
        # Estimate progress against the learned proprioceptive trajectory using only the live arm.
        offsets = np.arange(-4, 5)
        anchor = round(self.cursor)
        indices = np.clip(anchor+offsets, 0, len(self.curve)-1)
        delta = (self.curve[indices, 7:] - state) / np.array(
            [.006]*3 + [.035]*3 + [.003] + [.035]*6)
        cost = np.mean(delta**2, axis=1) + .08*offsets**2
        pos = indices[np.argmin(cost)] + (self.cursor - anchor)
        times = np.clip(pos + self.rate*np.arange(len(proposed)), 0, len(self.curve)-1)
        floor = times.astype(int)
        target = self.curve[floor,:7].copy()
        if self.rate != 1:
            fraction = (times-floor)[:,None]
            target += fraction*(self.curve[np.minimum(floor+1,len(self.curve)-1),:7]-target)
        if self.vla_feedback:
            # Limit the correction range to the scale of the training controller's tracking error.
            refrot = Rotation.from_rotvec(target[:,3:6].copy())
            delta = (refrot.inv() * Rotation.from_rotvec(proposed[:,3:6].copy())).as_rotvec()
            xyz = .25 * np.clip(proposed[:,:3]-target[:,:3], -.006, .006)
            angles = .25 * np.clip(delta, -.035, .035)
            grip = .15 * np.clip(proposed[:,6]-target[:,6], -.002, .002)
            if self.residual_alpha < 1:
                residual = np.column_stack((xyz, angles, grip)).astype(np.float32)
                last = self.applied_residual.copy()
                for i in range(len(residual)):
                    last += self.residual_alpha*(residual[i]-last)
                    residual[i] = last
                self.applied_residual = residual[self.executed_steps-1].copy()
                xyz, angles, grip = residual[:,:3], residual[:,3:6], residual[:,6]
            target[:,:3] += xyz
            target[:,6] += grip
            target[:,3:6] = (refrot * Rotation.from_rotvec(angles)).as_rotvec()
        target[:,6] = np.clip(target[:,6],0,.044)
        self.cursor = min(pos + self.rate*self.executed_steps, len(self.curve)-1)
        return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--sensor-starts', type=Path)
    args = parser.parse_args()
    fit(args.train, args.output, args.checkpoint, args.sensor_starts)
