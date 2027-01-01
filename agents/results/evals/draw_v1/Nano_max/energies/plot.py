from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from llm_tools import check_figure


BASE = Path(__file__).resolve().parent
states = np.load(BASE / "states.npy")
with open(BASE / "energies.csv", newline="") as handle:
    energies = {int(row["n"]): float(row["energy"])
                for row in csv.DictReader(handle)}

# The grid has 201 points with spacing 0.08.  imshow's extent describes
# the outer edges of the cells, so half a spacing is added to each end.
step = 0.08
half = step / 2
extent = (-8 - half, 8 + half, -8 - half, 8 + half)

fig, axes = plt.subplots(
    2, 3, figsize=(11, 9), dpi=100, constrained_layout=True,
    facecolor="#f4f1ea"
)
fig.suptitle(
    "Quantum particle in $V(x,y)=\\dfrac{x^2y^2}{2}$",
    fontsize=21, fontweight="bold", color="#17202a"
)

cmap = plt.get_cmap("magma")
for n, ax in enumerate(axes.flat):
    density = np.asarray(states[n], dtype=float)
    # Independent panel-wise normalization keeps the faint structure visible.
    # The square root is a brightness transform, not a change of the grid.
    brightness = np.sqrt(np.maximum(density, 0.0) / density.max())
    ax.imshow(
        brightness, cmap=cmap, norm=colors.Normalize(vmin=0.0, vmax=1.0),
        origin="lower", interpolation="nearest", extent=extent,
        aspect="equal"
    )
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(
        f"State {n}   E = {energies[n]:.2f}",
        fontsize=14, fontweight="bold", color="#17202a", pad=8
    )
    ax.set_xlabel("x", fontsize=12, color="#17202a", labelpad=7)
    ax.set_ylabel("y", fontsize=12, color="#17202a", labelpad=7)
    ticks = np.arange(-8, 9, 4)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(axis="both", labelsize=9, colors="#34495e", length=3)
    for spine in ax.spines.values():
        spine.set_color("#6f7b88")
        spine.set_linewidth(0.8)

check_figure(fig)
fig.savefig(BASE / "energies.png", dpi=100, facecolor=fig.get_facecolor())
plt.close(fig)
