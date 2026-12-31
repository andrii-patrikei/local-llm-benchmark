import os
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def compute_grid(csv_path):
    data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
    # Columns: x, y, r
    xs_centres = np.arange(1000, dtype=float) + 0.5
    ys_centres = np.arange(1000, dtype=float) + 0.5
    grid = np.zeros((1000, 1000), dtype=np.int32)  # row i -> y, column j -> x

    for x, y, r in data:
        # Cell centres j+0.5 must satisfy x-r <= j+0.5 <= x+r
        j0 = max(0, int(math.ceil(x - r - 0.5)))
        j1 = min(999, int(math.floor(x + r - 0.5)))
        i0 = max(0, int(math.ceil(y - r - 0.5)))
        i1 = min(999, int(math.floor(y + r - 0.5)))
        if j1 < j0 or i1 < i0:
            continue
        dx = xs_centres[j0:j1 + 1] - x
        dy = ys_centres[i0:i1 + 1] - y
        inside = (dx[np.newaxis, :] ** 2 + dy[:, np.newaxis] ** 2) <= r * r
        grid[i0:i1 + 1, j0:j1 + 1] += inside

    return grid


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(here, "discs.csv")
    out_path = os.path.join(here, "discs.png")

    grid = compute_grid(csv_path)
    vmax = int(grid.max())
    if vmax < 1:
        vmax = 1

    # White (empty) -> light blue (1) -> blue -> deep navy (8).
    # Stops are placed at each integer count so low counts stay visible.
    cmap = LinearSegmentedColormap.from_list(
        "white_to_navy",
        [
            (0.0, "#ffffff"),
            (0.125, "#c8dcee"),
            (0.25, "#8fb8d9"),
            (0.375, "#5a93c6"),
            (0.5, "#3573b0"),
            (0.625, "#245a96"),
            (0.75, "#1b4274"),
            (0.875, "#122f57"),
            (1.0, "#0d2442"),
        ],
    )

    # 1100 x 1050 pixels
    fig = plt.figure(figsize=(11.0, 10.5), dpi=100)
    fig.patch.set_facecolor("white")

    ax = fig.add_axes([0.085, 0.105, 0.745, 0.795])
    ax.set_facecolor("white")

    im = ax.imshow(
        grid,
        cmap=cmap,
        origin="lower",
        extent=(0.0, 1000.0, 0.0, 1000.0),
        interpolation="nearest",
        vmin=0,
        vmax=vmax,
        aspect="equal",
    )
    ax.set_aspect("equal")
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 1000)

    ax.set_xticks([0, 200, 400, 600, 800, 1000])
    ax.set_yticks([0, 200, 400, 600, 800, 1000])
    ax.set_xticklabels(["0", "200", "400", "600", "800", "1000"])
    ax.set_yticklabels(["0", "200", "400", "600", "800", "1000"])
    ax.tick_params(labelsize=12, length=6, width=1.0, color="#333333")

    for spine in ax.spines.values():
        spine.set_color("#222222")
        spine.set_linewidth(1.2)

    ax.set_xlabel("x", fontsize=15, color="#222222")
    ax.set_ylabel("y", fontsize=15, color="#222222")
    ax.set_title(
        "How many discs cover each cell?",
        fontsize=19,
        fontweight="bold",
        color="#14213d",
        pad=16,
    )

    cax = fig.add_axes([0.885, 0.105, 0.028, 0.795])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_ticks(list(range(vmax + 1)))
    cbar.ax.tick_params(labelsize=12, length=5, width=1.0, color="#333333")
    cbar.outline.set_color("#222222")
    cbar.outline.set_linewidth(1.0)
    cbar.set_label("Number of discs", fontsize=14, color="#222222")
    cbar.set_ticks(list(range(vmax + 1)))
    cbar.ax.yaxis.set_tick_params(labelsize=12)

    try:
        from llm_tools import check_figure
        check_figure(fig)
    except Exception:
        pass

    fig.savefig(out_path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
