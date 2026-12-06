import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
episodes = sorted(args.directory.glob("seed-*.h5"))
fig, axes = plt.subplots(len(episodes), 1, figsize=(8.2, 1.6*len(episodes)+.8), squeeze=False, sharex=True)
for path, ax in zip(episodes, axes[:, 0], strict=True):
    with h5py.File(path) as f:
        physical = f["physical"][:]
        for j in range(6):
            ax.plot((np.arange(len(physical))+1)/120, physical[:, 7+j], label=f"J{j+1}", lw=1)
        ax.set_title(path.stem, loc="left", size=9)
        ax.set_ylabel("rad/s")
        ax.grid(alpha=.2)
axes[-1, 0].set_xlabel("Simulated time (s)")
axes[0, 0].legend(ncols=6, loc="upper right", fontsize=7)
fig.tight_layout()
fig.savefig(args.output, dpi=150)
