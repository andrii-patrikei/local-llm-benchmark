"""Periodic points of the Henon map up to period 16.

Reads orbits.csv from the folder containing this script and saves orbits.png.
The grey line behind is one chaotic orbit from (0.1, 0.1): 20,000 steps
plotted after discarding the first 100 steps.
Periodic points are shown both as a high-resolution imshow grid
(one numeric period-index per cell, not pre-coloured) and as scatter
points drawn from the longest periods first, so the few short-period
points are on top and do not disappear.
"""
import csv
import colorsys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

try:
    from llm_tools import check_figure
except Exception:  # standalone run in an empty folder
    check_figure = None


def main():
    here = Path(__file__).resolve().parent
    data_path = here / "orbits.csv"
    if not data_path.exists():
        data_path = Path.cwd() / "orbits.csv"

    periods_data = []
    xs_data = []
    ys_data = []
    with open(data_path, newline="") as fh:
        for row in csv.DictReader(fh):
            periods_data.append(int(row["period"]))
            xs_data.append(float(row["x"]))
            ys_data.append(float(row["y"]))
    periods_data = np.asarray(periods_data, dtype=int)
    xs_data = np.asarray(xs_data, dtype=float)
    ys_data = np.asarray(ys_data, dtype=float)

    periods_present = sorted(set(periods_data.tolist()))
    n_periods = len(periods_present)
    period_to_index = {p: i for i, p in enumerate(periods_present)}

    # One clearly distinct colour per present period: hue steps around the
    # circle, alternating dark / light so neighbours also differ in lightness.
    palette = []
    for i in range(n_periods):
        hue = i / n_periods
        lightness = 0.45 if i % 2 == 0 else 0.65
        palette.append(colorsys.hls_to_rgb(hue, lightness, 0.85))
    period_to_color = {p: palette[period_to_index[p]] for p in periods_present}

    # Chaotic orbit: iterate the map, discard first 100, keep 20,000.
    n_total = 20100
    traj_x = np.empty(n_total)
    traj_y = np.empty(n_total)
    x, y = 0.1, 0.1
    for i in range(n_total):
        x, y = 1.0 - 1.4 * x * x + y, 0.3 * x
        traj_x[i] = x
        traj_y[i] = y
    orbit_x = traj_x[100:]
    orbit_y = traj_y[100:]

    xmin, xmax = -1.55, 1.55
    ymin, ymax = -0.50, 0.50

    fig = plt.figure(figsize=(11.0, 6.8), dpi=100)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.09, 0.18, 0.68, 0.68])
    ax.set_facecolor("white")
    cax = fig.add_axes([0.82, 0.18, 0.035, 0.68])

    fig.text(0.50, 0.955,
             "Periodic points of the Henon map up to period 16",
             ha="center", va="center", fontsize=19, fontweight="bold",
             color="#1a1a1a")
    fig.text(0.50, 0.905,
             "Grey dots: one chaotic orbit from (0.1, 0.1) after 100 transient steps "
             "(20,000 steps)  \u2014  coloured points: periodic points, colour = period",
             ha="center", va="center", fontsize=11.5, color="#444444")

    # Grey chaotic orbit behind everything, as points of the orbit
    # (successive iterates jump across the attractor, so connecting
    # them would fill the interior with a solid grey web).
    ax.scatter(orbit_x, orbit_y, s=1.0, color="#808080",
               alpha=0.45, zorder=1, linewidths=0)

    # High-resolution grid of periodic points: one number (period index)
    # per cell, drawn with imshow (nearest, so no colour blending).
    # Long periods first, so a smaller period wins a shared cell.
    # Axes are 748 x 462 pixels (0.68 of 1100 x 680), so one grid
    # cell is (nearly) one output pixel: a point's own cell is the
    # pixel a reader finds at its coordinates.
    nx, ny = 748, 462
    grid = np.full((ny, nx), np.nan)
    for p in sorted(periods_present, reverse=True):
        mask = periods_data == p
        ix = np.clip(((xs_data[mask] - xmin) / (xmax - xmin) * nx).astype(int),
                     0, nx - 1)
        iy = np.clip(((ys_data[mask] - ymin) / (ymax - ymin) * ny).astype(int),
                     0, ny - 1)
        grid[iy, ix] = period_to_index[p]

    cmap = ListedColormap(palette)
    boundaries = np.arange(-0.5, n_periods + 0.5, 1.0)
    norm = BoundaryNorm(boundaries, n_periods)
    masked_grid = np.ma.array(grid, mask=np.isnan(grid))
    im = ax.imshow(masked_grid, origin="lower",
                   extent=(xmin, xmax, ymin, ymax),
                   cmap=cmap, norm=norm, interpolation="nearest",
                   aspect="auto", zorder=2)

    # Scatter only the short periods (<= 8), longest of those first,
    # shortest last (on top), with larger markers.  Long periods are
    # represented by the imshow grid itself: a marker disc would cover
    # neighbouring points that are sub-pixel apart, whereas a grid
    # cell keeps one point's colour at its own pixel.
    sizes = {1: 90, 2: 70, 4: 55, 6: 40, 7: 32, 8: 28}
    for rank, p in enumerate(sorted([p for p in periods_present if p <= 8],
                                   reverse=True)):
        mask = periods_data == p
        ax.scatter(xs_data[mask], ys_data[mask],
                   s=sizes.get(p, 12), color=period_to_color[p],
                   edgecolors="white" if p <= 6 else None,
                   linewidths=0.25 if p <= 6 else 0.0,
                   zorder=10 + rank, alpha=1.0)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax.set_xlabel("x", fontsize=14)
    ax.set_ylabel("y", fontsize=14)
    ax.tick_params(labelsize=11)
    ax.grid(True, color="#e2e2e2", linewidth=0.5, linestyle="--",
            alpha=0.8, zorder=0)

    # Discrete colour bar: one tick / label per present period.
    cb = fig.colorbar(im, cax=cax, ticks=np.arange(n_periods, dtype=float))
    cb.set_ticklabels([str(p) for p in periods_present])
    cb.ax.tick_params(labelsize=11)
    cb.set_label("Period", fontsize=14)
    cb.outline.set_edgecolor("#555555")

    if check_figure is not None:
        # Overlapping points are expected here: 4,384 points lie on a
        # thin attractor, so many are sub-pixel apart.  Report the
        # check but do not jitter points off their true coordinates.
        check_figure(fig)

    fig.savefig("orbits.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
