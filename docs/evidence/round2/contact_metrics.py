"""Recompute pull contact and command tracking from the original post-physics substeps."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np


def measure(path, source_dir, group, status):
    with h5py.File(path) as f:
        phase = np.char.strip(f['phase'][:].astype('U'))
        samples = f['physical'][:].reshape(len(phase), 4, -1)
        if group.endswith('skillgen'):
            source = f.attrs['source_seed']
            with h5py.File(source_dir / source) as original:
                pull_source = np.flatnonzero(np.char.strip(original['phase'][:].astype('U')) == 'pull')
            pull = np.isin(f['planned_source_frame'][:len(phase)], pull_source)
        else:
            source = path.name
            pull = phase == 'pull'
        accepted = status != 'numerical_abort' and bool(f.attrs['success'])
        row = dict(group=group, episode=path.stem, source=source, status=status, accepted=accepted, frames=len(phase),
                   final_hinge_deg=samples[-1,-1,0], final_handle_deg=samples[-1,-1,1],
                   max_single_n=samples[:,:,3:5].max(), peak_joint_velocity=np.abs(samples[:,:,7:]).max(),
                   max_lead_rad=np.abs(f['action_joint'][:,:6]-f['obs/q_meas'][:,:6]).max(),
                   pull_ticks=4*int(pull.sum()))
        if pull.any():
            trace = samples[pull].reshape(-1, samples.shape[-1])
            fingers = trace[:, 3:5]
            bilateral = fingers.min(axis=1)
            error = f['action_eef'][:,:3][pull] - f['obs/eef_meas'][:,:3][pull]
            row.update(min_bilateral_n=bilateral.min(), median_bilateral_n=np.median(bilateral),
                       fraction_one_or_both_zero=np.mean(bilateral == 0), fraction_both_zero=np.mean(fingers.max(axis=1) == 0),
                       fraction_bilateral_3n=np.mean(bilateral >= 3), max_single_pull_n=fingers.max(),
                       pull_end_handle_deg=trace[-1,1], max_tracking_error_mm=1000*np.linalg.norm(error,axis=1).max())
        return row


def collect(root, group, source_name):
    source = root / source_name
    seeds = [measure(path, source, group, 'seed') for path in sorted(source.glob('seed-*.h5'))]
    aug = root / 'skillgen'
    replay = []
    for attempt in json.loads((aug / 'results.json').read_text())['episodes']:
        if attempt['status'] != 'planning_failed':
            replay.append(measure(aug / attempt['file'], source, group+'-skillgen', attempt['status']))
    return seeds + replay


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--round1', required=True, type=Path)
    p.add_argument('--round2', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    nominal = args.round2 / 'nominal'
    rows = collect(args.round1, 'r1', 'seeds')
    rows.extend(measure(path, nominal, 'r2-nominal', 'seed') for path in sorted(nominal.glob('seed-*.h5')))
    baseline = args.round2 / 'stratified-smoothstep'
    rows.extend(measure(path, baseline, 'r2-stratified-smoothstep', 'seed') for path in sorted(baseline.glob('seed-*.h5')))
    retimed = args.round2 / 'stratified-joint-speed'
    for path in sorted(retimed.glob('seed-*.h5')):
        status = 'numerical_abort' if (retimed / ('failure-'+path.stem.split('-')[1]+'.json')).exists() else 'seed'
        rows.append(measure(path, retimed, 'r2-stratified-joint-speed', status))
    rows.extend(collect(args.round2, 'r2-stratified', 'stratified'))
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
