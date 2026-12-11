"""Plot the two measured outcomes at stations 102 and 105, including the terminated prefix."""
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('directory', type=Path)
p.add_argument('output', type=Path)
args = p.parse_args()
fig, axes = plt.subplots(3, 2, figsize=(9.5, 7.3), sharex=True, sharey='row', layout='constrained')
colors = ['#225f93', '#b84c18']
for col, seed in enumerate((102, 105)):
    for profile, color in zip(('smoothstep', 'joint-speed'), colors, strict=True):
        path = args.directory / ('stratified-'+profile) / f'seed-{seed}.h5'
        with h5py.File(path) as f:
            phase = np.char.strip(f['phase'][:].astype('U'))
            start = np.flatnonzero(phase == 'pull')[0] * 4
            trace = f['physical'][start:]
        time = np.arange(1, len(trace)+1) / 120
        axes[0, col].plot(time, trace[:,0], color=color, lw=1.5)
        axes[0, col].plot(time, trace[:,1], color=color, ls='--', lw=1.1)
        axes[1, col].plot(time, trace[:,3:5].max(axis=1), color=color, lw=.9, alpha=.5)
        axes[1, col].plot(time, trace[:,3:5].min(axis=1), color=color, lw=1.25)
        axes[2, col].plot(time, trace[:,11], color=color, lw=1)
    axes[0, col].set_title(f'Stratified seed {seed}', loc='left', fontweight='bold')
    axes[0, col].axhline(30, lw=.7, color='0.5', ls=':')
    axes[1, col].set_yscale('symlog', linthresh=5)
    axes[1, col].set_yticks([0, 3, 30, 300, 3000], labels=['0','3','30','300','3000'])
    axes[2, col].axhline(5, lw=.7, color='0.5', ls=':')
    axes[2, col].set_xlabel('Time from pull onset (s)')
    for ax in axes[:, col]:
        ax.axvline(4, color='0.5', ls=':', lw=.8)
        ax.set_xlim(0, 4.4)
        ax.grid(alpha=.16)
axes[0,0].set_ylabel('Hinge / handle angle (°)')
axes[1,0].set_ylabel('Finger contact force (N)')
axes[2,0].set_ylabel('J5 velocity (rad/s)')
fig.legend(handles=[Line2D([],[],color=c,label=s,lw=2) for c,s in zip(colors,('Original timing','Joint-speed timing'))],
           loc='outside upper center', ncol=2, frameon=False)
fig.savefig(args.output, dpi=160)
