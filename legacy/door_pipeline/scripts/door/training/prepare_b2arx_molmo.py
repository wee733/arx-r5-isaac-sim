"""Make a zero-video-copy LeRobot view with train-only relative-action statistics."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from b2arx_relative_actions import transform_chunk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='original training LeRobot v3')
    parser.add_argument('lineage', type=Path, help='matching v2.1 training lineage JSONL')
    parser.add_argument('output', type=Path)
    parser.add_argument('--horizon', type=int, default=16)
    args = parser.parse_args()
    root = args.root.resolve()
    info = json.loads((root / 'meta/info.json').read_text())
    lineage = [json.loads(line) for line in args.lineage.read_text().splitlines()]
    if (len(lineage) != info['total_episodes'] or any(
            row['split'] != 'train' or row['source_id'] in {'G04', 'G05'} for row in lineage)):
        raise ValueError('Unexpected training set')
    columns = ['episode_index', 'observation.state', 'action']
    episodes = pq.read_table(root / 'data', columns=columns).to_pandas()
    state_chunks, action_chunks = [], []
    for ep, part in episodes.groupby('episode_index', sort=False):
        states = np.stack(part['observation.state'])
        actions = np.stack(part['action'])
        if len(states) != lineage[ep]['physical_metrics']['frames']:
            raise ValueError(f'Episode {ep} does not match audited training split')
        state_chunks.append(states)
        for index, state in enumerate(states):
            action = actions[index:index + args.horizon]
            relative = transform_chunk(state, action)
            if index in (0, len(states) // 2):
                np.testing.assert_allclose(transform_chunk(state, relative, inverse=True), action, atol=1e-5)
            action_chunks.append(relative)
    meta = args.output / 'meta'
    meta.mkdir(parents=True, exist_ok=False)
    for name in ('data', 'videos'):
        (args.output / name).symlink_to(root / name, target_is_directory=True)
    for item in (root / 'meta').iterdir():
        if item.name != 'stats.json':
            (meta / item.name).symlink_to(item, target_is_directory=item.is_dir())
    stats = json.loads((root / 'meta/stats.json').read_text())
    for key, values in [('observation.state', state_chunks), ('action', action_chunks)]:
        x = np.concatenate(values)
        stats[key] = {'min': x.min(0).tolist(), 'max': x.max(0).tolist(), 'count': [len(x)],
                      'mean': x.mean(0, dtype=np.float64).tolist(), 'std': x.std(0, dtype=np.float64).tolist()}
        for q in (.01, .1, .9, .99):
            stats[key][f'q{int(100*q):02d}'] = np.quantile(x, q, axis=0).tolist()
    (meta / 'stats.json').write_text(json.dumps(stats, indent=2))
    (args.output / 'b2arx_contract.json').write_text(json.dumps({
        'frame': 'current R5a mount', 'translation': 'target minus chunk-start measured EEF',
        'rotation': 'log(R_observation.inv() * R_target)', 'gripper': 'absolute finger metres',
        'horizon': args.horizon, 'train_sources': sorted({r['source_id'] for r in lineage})}, indent=2))


if __name__ == '__main__':
    main()
