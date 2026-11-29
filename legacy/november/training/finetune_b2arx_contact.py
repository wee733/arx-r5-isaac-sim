"""Continue official N1.7 full fine-tuning with extra grasp-transition windows."""
import json
import os
from pathlib import Path
import runpy

import numpy as np
import pyarrow.parquet as pq
from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset


def grasp_transitions(root):
    rows = [json.loads(line) for line in (root / 'meta/autodata_lineage.jsonl').read_text().splitlines()]
    transitions = {}
    for row in rows:
        if row['split'] != 'train' or row['source_id'] in {'G04', 'G05'}:
            raise ValueError(f"Unexpected training source {row['source_id']}")
        ep = row['episode_index']
        table = pq.read_table(root / f'data/chunk-000/episode_{ep:06d}.parquet', columns=['action'])
        opening = np.asarray(table['action'].to_pylist())[:, 6]
        crossings = np.flatnonzero((opening[:-1] >= .014) & (opening[1:] < .014)) + 1
        if len(crossings) != 1:
            raise ValueError(f'Episode {ep} has {len(crossings)} closing transitions')
        transitions[ep] = int(crossings[0])
    return transitions


def main():
    original_shard = ShardedSingleStepDataset.shard_dataset

    def shard(self):
        original_shard(self)
        transitions = grasp_transitions(Path(self.dataset_path))
        count = 0
        for episodes in self.sharded_episodes:
            for ep, indices in episodes:
                chosen = self.rng.random(len(indices)) < .25
                switch = transitions[ep]
                indices[chosen] = self.rng.integers(max(0, switch - 28),
                    min(self.get_effective_episode_length(ep), switch + 13), size=chosen.sum())
                count += int(chosen.sum())
        path = Path(os.environ['B2ARX_EVIDENCE']) / 'contact_sampling.json'
        path.write_text(json.dumps(dict(dataset=str(self.dataset_path), episode_switches=transitions,
            resampled=count, total=int(sum(self.shard_lengths)), window=[-28, 12]), indent=2))

    ShardedSingleStepDataset.shard_dataset = shard
    runpy.run_path(os.environ['B2ARX_OFFICIAL_LAUNCH'], run_name='__main__')


if __name__ == '__main__':
    main()
