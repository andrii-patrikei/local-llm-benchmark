from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D

from llm_tools import check_figure


# Read the periodic points supplied with this script.
folder = Path(__file__).resolve().parent
with (folder / "orbits.csv").open(newline="") as handle:
    rows = list(csv.DictReader(handle))

period = np.array([int(row["period"]) for row in rows], dtype=int)
x = np.array([float(row["x"]) for row in rows], dtype=float)
y = np.array([float(row["y"]) for row in rows], dtype=float)
present_periods = np.array(sorted(set(period)), dtype=int)

# Generate 20,000 orbit states after discarding the first 100 iterations.
# The map is updated simultaneously, so both coordinates use the old state.
orbit_x = []
orbit_y = []
x_now, y_now = 0.1, 0.1
for step in range(100 + 20000):
    x_now, y_now = 1.0 - 1.4 * x_now * x_now + y_now, 0.3 * x_now
    if step >= 100:
        orbit_x.append(x_now)
        orbit_y.append(y_now)
orbit_x = np.asarray(orbit_x)
orbit_y = np.asarray(orbit_y)

# A dark, quiet background makes the coloured periodic points and grey path clear.
background = "#0c1322"
foreground = "#e8edf5"
grid_colour = "#263248"

# Sixteen different colours, one for each possible period.  The colour bar is
# discrete, rather than a continuous interpolation between periods.
period_colours = plt.get_cmap("rainbow")(np.linspace(0.0, 1.0, 16))
period_cmap = ListedColormap(period_colours, name="period_colours")
period_norm = BoundaryNorm(np.arange(0.5, 17.5, 1.0), period_cmap.N)

fig = plt.figure(figsize=(11, 10), dpi=100, facecolor=background)
fig.subplots_adjust(left=0.08, right=0.80, bottom=0.17, top=0.86)
ax = fig.add_subplot(111)
ax.set_facecolor(background)

# The chaotic trajectory is behind every periodic point.
ax.plot(
    orbit_x,
    orbit_y,
    color="#8792a2",
    linewidth=0.35,
    alpha=0.32,
    zorder=1,
)

ax.set_axisbelow(True)
ax.grid(True, color=grid_colour, linewidth=0.6, alpha=0.65)

# Draw long-period points first.  Short-period points get larger markers and
# white rims, and are drawn last so they remain visible among the dense set.
for p in sorted(present_periods, reverse=True):
    mask = period == p
    if p == 1:
        size, rim, rim_width = 180, "white", 1.0
    elif p == 2:
        size, rim, rim_width = 140, "white", 0.9
    elif p == 4:
        size, rim, rim_width = 90, "white", 0.8
    elif p == 6:
        size, rim, rim_width = 60, "white", 0.7
    elif p == 7:
        size, rim, rim_width = 35, "none", 0.0
    else:
        size, rim, rim_width = 16, "none", 0.0
    ax.scatter(
        x[mask],
        y[mask],
        s=size,
        c=[period_colours[p - 1]],
        marker="o",
        edgecolors=rim,
        linewidths=rim_width,
        alpha=1.0,
        zorder=3 + (16 - p),
    )

# Real data coordinates and conventional axis direction.
ax.set_xlim(-1.42, 1.42)
ax.set_ylim(-0.48, 0.48)
ax.set_xticks([-1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2])
ax.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4])
ax.set_xlabel("x", color=foreground, fontsize=14, labelpad=10)
ax.set_ylabel("y", color=foreground, fontsize=14, labelpad=10)
ax.set_title(
    "Periodic points of the Hénon map (periods 1–16)",
    color=foreground,
    fontsize=18,
    pad=16,
)
ax.tick_params(axis="both", colors=foreground, labelsize=10)
for spine in ax.spines.values():
    spine.set_color("#52627a")

# A labelled discrete colour bar explains every period colour.
sm = plt.cm.ScalarMappable(norm=period_norm, cmap=period_cmap)
colourbar = fig.colorbar(
    sm,
    ax=ax,
    orientation="vertical",
    ticks=present_periods,
    shrink=0.72,
    pad=0.025,
    aspect=22,
)
colourbar.set_label("Period", color=foreground, fontsize=13)
colourbar.ax.tick_params(colors=foreground, labelsize=9)

# Keep the explanation of the grey trajectory outside the data axes.
grey_handle = Line2D(
    [0], [0], color="#8792a2", linewidth=1.2, alpha=0.65,
    label="Grey: chaotic orbit (20,000 steps; first 100 discarded)",
)
fig.legend(
    handles=[grey_handle],
    loc="lower center",
    bbox_to_anchor=(0.40, 0.025),
    frameon=False,
    fontsize=10,
    labelcolor=foreground,
)

# This check is intentionally immediately before saving.  Close periodic points
# are expected in this data set; text/layout problems, if any, are printed here.
check_figure(fig)
fig.savefig(folder / "orbits.png", facecolor=background, dpi=100)
plt.close(fig)
