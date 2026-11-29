"""Build a LeRobot train split from fresh compact, independently replayed B2ARX demonstrations."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import shutil
import sys
import tempfile

import av
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from arx_door.autodata.b2arx_pose_codec import encode
from export_door_lerobot import statistics, write_json, write_jsonl


def verified(path):
    row = json.loads((path / 'result.json').read_text())
    if not (row['success'] and row['physical_metrics']['accepted'] and row['whole_body_acceptance']['accepted']):
        raise ValueError(f'Physical gates failed for {path}')
    return row


def video(source, destination, start, length):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if start:
        with av.open(str(source)) as src, av.open(str(destination), 'w') as dst:
            encoder = dst.add_stream('libx264', rate=30, options={'crf':'17', 'threads':'2'})
            encoder.width, encoder.height, encoder.pix_fmt = 640, 480, 'yuv420p'
            for index, frame in enumerate(src.decode(video=0)):
                if index < start:
                    continue
                frame.pts, frame.time_base = index-start, Fraction(1,30)
                for packet in encoder.encode(frame):
                    dst.mux(packet)
            for packet in encoder.encode():
                dst.mux(packet)
    else:
        destination.symlink_to(source.resolve())
    with av.open(str(destination)) as file:
        stream = file.streams.video[0]
        decoded = sum(1 for _ in file.decode(stream))
        shape = (decoded, stream.width, stream.height, stream.average_rate)
    if shape != (length, 640, 480, 30):
        raise ValueError(f'Frame mismatch for {destination}: got {shape}, expected {(length, 640, 480, 30)}')


def export(recovery, parent, output):
    plan = json.loads((recovery / 'plan.json').read_text())
    episodes, stats, lineage, offset = [], [], [], 0
    meta = output / 'meta'
    meta.mkdir()
    for name in ('info.json', 'stats.json', 'relative_stats.json', 'tasks.jsonl', 'modality.json'):
        shutil.copy2(parent / 'meta' / name, meta / name)
    vocabulary = [json.loads(line)['task'] for line in (meta / 'tasks.jsonl').read_text().splitlines()]
    for row in plan:
        eid = row['name']
        checks = sorted(recovery.glob(f'job_*/check_{eid}/result.json'))
        ready = [p.parent for p in checks if json.loads(p.read_text()).get('success')]
        if not ready:
            continue
        replay = ready[-1]
        check = verified(replay)
        source = Path(check['source_demonstrations'][0])
        if not source.is_absolute():
            raise ValueError(f'Expected absolute source from replay at {replay}')
        result = verified(source)
        if source.name != eid or source.resolve() == replay.resolve() or check.get('pose_codec') != 'XYZ_ROTVEC float32 -> quaternion_xyzw float32':
            raise ValueError(f'Invalid replay lineage at {replay}')
        if result['pose'] != row['pose'] or result['seed'] != row['seed']:
            raise ValueError(f'Unexpected training station at {source}')
        if not result['camera_evidence']['capture_protocol_verified']:
            raise ValueError(f'Camera protocol incomplete at {source}')
        lang = json.loads((source / 'language.json').read_text())
        if lang['instructions'] != vocabulary[:-1]:
            raise ValueError('Training language changed')
        start = result['imitation_start_frame']
        with h5py.File(source / 'generated.hdf5') as f, h5py.File(replay / 'generated.hdf5') as rf:
            data = f['data/demo_0']
            action_full = encode(data['actions'][:])
            replay_action = encode(rf['data/demo_0/actions'][:])
            if len(action_full) != result['camera_evidence']['frames_verified'] or len(action_full) != check['frames']:
                raise ValueError(f'Incomplete replay of {eid}')
            np.testing.assert_allclose(replay_action, action_full, rtol=0, atol=2e-6)
            action = action_full[start:]
            joints = data['obs/joint_pos'][start:]
            pose = data['obs/datagen_info/eef_pose/link6'][start:]
            stage = data['obs/diagnostics/phase_id'][start:].reshape(-1)
            np.testing.assert_array_equal(stage, lang['phase_ids'][start:])
        state = np.column_stack((pose[:, :3, 3], Rotation.from_matrix(pose[:, :3, :3]).as_rotvec(),
                                 joints[:, 6], joints[:, :6])).astype('float32')
        n, ep = len(state), len(episodes)
        if n == 0 or state.shape != (n, 13) or action.shape != (n, 7) or not (np.isfinite(state).all() and np.isfinite(action).all()):
            raise ValueError(f'Invalid data in {source}')
        numeric = {'observation.state': state, 'action': action}
        columns = {key: pa.array(value.tolist(), type=pa.list_(pa.float32(), value.shape[1])) for key, value in numeric.items()}
        ids = np.full(n, len(vocabulary) - 1, dtype=np.int64)
        columns.update(timestamp=pa.array(np.arange(n)/30, type=pa.float32()), frame_index=np.arange(n),
                       episode_index=np.full(n, ep), index=np.arange(offset, offset+n), task_index=ids,
                       **{'annotation.human.stage_description': stage, 'annotation.human.task_description': ids})
        filename = f'episode_{ep:06d}'
        dest = output / 'data/chunk-000' / (filename + '.parquet')
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(columns), dest)
        for camera in ('wrist', 'ego'):
            video(source / f'{camera}.mp4', output / f'videos/chunk-000/observation.images.{camera}' / (filename+'.mp4'), start, n)
        episodes.append(dict(episode_index=ep, tasks=[vocabulary[-1]]+[vocabulary[i] for i in sorted(set(stage))], length=n))
        stats.append(dict(episode_index=ep, stats={k:statistics(v) for k,v in numeric.items()}))
        lineage.append(dict(episode_index=ep, split='train', source_id=eid, run=str(source), pose_replay=str(replay),
                            excluded_prefix_frames=start, frames=n, pose=row['pose']))
        offset += n
    if not episodes:
        raise ValueError('No completed independent replays')
    for key, rows in [('episodes', episodes), ('episodes_stats', stats), ('autodata_lineage', lineage)]:
        write_jsonl(meta / (key + '.jsonl'), rows)
    info = json.loads((meta / 'info.json').read_text())
    info.update(total_episodes=len(episodes), total_frames=offset, total_videos=2*len(episodes), splits={'train':f'0:{len(episodes)}'})
    write_json(meta / 'info.json', info)
    write_json(meta / 'normalization_source.json', {'train_only_parent': str(parent), 'reason': 'Continue using calibrated parent policy units'})
    shutil.copytree(parent / 'training', output / 'training')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('recovery', 'parent', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / 'data'
        stage.mkdir()
        export(args.recovery.resolve(), args.parent.resolve(), stage)
        stage.rename(args.output)
