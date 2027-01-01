from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.patches import Patch
from llm_tools import check_figure


# The coordinates in the file are cell centres, not cell edges.
data = np.load(Path(__file__).resolve().parent / "ship.npy")
nrows, ncols = data.shape

# Work in the stated units of 1e-31.  The half-cell extension makes the
# centre of column j and row i exactly (j-900)/900 and (i-600)/900.
cell = 1.0 / 900.0
xmin = (0 - 900) / 900.0 - cell / 2.0
xmax = (ncols - 1 - 900) / 900.0 + cell / 2.0
ymin = (0 - 600) / 900.0 - cell / 2.0
ymax = (nrows - 1 - 600) / 900.0 + cell / 2.0
extent = (xmin, xmax, ymin, ymax)

background = "#101426"
text = "#f2f0e8"
inside_colour = "#f4e7c3"

# Viridis is sequential and perceptually ordered; zeros are masked rather
# than assigned a colour that could also be used by an escape count.
cmap = plt.get_cmap("viridis").copy()
cmap.set_bad(inside_colour)
positive = data[data > 0]
vmin = float(positive.min())
vmax = float(data.max())
norm = PowerNorm(vmin=vmin, vmax=vmax, gamma=0.2, clip=True)
masked = np.ma.masked_equal(data, 0)

fig = plt.figure(figsize=(12, 10), dpi=100, facecolor=background)
# This rectangle has physical aspect ratio 1.5, equal to the data extent.
ax = fig.add_axes([0.10, 0.19, 0.705, 0.564], facecolor=background)
image = ax.imshow(
    masked,
    cmap=cmap,
    norm=norm,
    origin="lower",
    extent=extent,
    interpolation="nearest",
    resample=False,
    aspect="equal",
)
ax.set_xlabel("x  (units of $10^{-31}$)", fontsize=14, color=text, labelpad=14)
ax.set_ylabel("y  (units of $10^{-31}$)", fontsize=14, color=text, labelpad=14)
ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
ax.set_yticks([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6])
# Setting a tick outside an automatic limit can expand that limit; restore
# the exact cell edges so no extra half-cell or scaling drift is introduced.
ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)
ax.set_aspect("equal", adjustable="box")
ax.tick_params(axis="both", colors=text, labelsize=11)
for spine in ax.spines.values():
    spine.set_color("#7f8795")

fig.text(0.10, 0.955, "Burning Ship — a very deep zoom", fontsize=23,
         fontweight="bold", color=text, ha="left", va="top")
fig.text(0.10, 0.895,
         "Escape-step counts · coordinates measured from the middle in units of $10^{-31}$",
         fontsize=12, color="#b9c2d0", ha="left", va="top")

# A vertical colour bar uses the same raw counts and power mapping.
cax = fig.add_axes([0.835, 0.19, 0.022, 0.564], facecolor=background)
cbar = fig.colorbar(image, cax=cax, orientation="vertical")
cbar.set_label("Escape steps (power scale, γ = 0.2)", fontsize=13, color=text, labelpad=18)
cbar.set_ticks([500, 1000, 2000, 5000, 10000, 20000],
               labels=["500", "1,000", "2,000", "5,000", "10,000", "20,000"])
cbar.ax.tick_params(axis="y", colors=text, labelsize=10)
cbar.outline.set_edgecolor("#7f8795")
for label in cbar.ax.get_yticklabels():
    label.set_color(text)

# The masked inside cells are identified outside the data and colour bar.
inside_handle = Patch(facecolor=inside_colour, edgecolor=text, linewidth=0.8,
                      label="Inside (0 escapes)")
legend = fig.legend(handles=[inside_handle], loc="lower right",
                    bbox_to_anchor=(0.985, 0.025), frameon=False,
                    fontsize=12)
for label in legend.get_texts():
    label.set_color(text)

check_figure(fig)
fig.savefig(Path(__file__).resolve().parent / "ship.png", dpi=100,
            facecolor=background, edgecolor="none")
plt.close(fig)
