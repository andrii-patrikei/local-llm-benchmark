from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from llm_tools import check_figure


SIZE = 1000
DATA_FILE = Path(__file__).resolve().parent / "discs.csv"
OUTPUT_FILE = Path(__file__).resolve().parent / "discs.png"


def make_coverage_grid(discs):
    """Count discs containing each cell centre, with row zero at y=0."""
    coverage = np.zeros((SIZE, SIZE), dtype=np.int32)
    centres = np.arange(SIZE, dtype=float) + 0.5

    # A disc can only affect the cells in its bounding box.  searchsorted
    # gives exclusive bounds, while the distance test below retains edges.
    for x, y, radius in discs:
        row_start = np.searchsorted(centres, y - radius, side="left")
        row_stop = np.searchsorted(centres, y + radius, side="right")
        col_start = np.searchsorted(centres, x - radius, side="left")
        col_stop = np.searchsorted(centres, x + radius, side="right")
        if row_start >= row_stop or col_start >= col_stop:
            continue

        dy = centres[row_start:row_stop] - y
        dx = centres[col_start:col_stop] - x
        inside = (dy[:, None] ** 2 + dx[None, :] ** 2) <= radius ** 2
        coverage[row_start:row_stop, col_start:col_stop] += inside

    return coverage


def main():
    discs = np.loadtxt(DATA_FILE, delimiter=",", skiprows=1)
    coverage = make_coverage_grid(discs)

    background = "#0b1020"
    foreground = "#e7edf7"
    cmap = LinearSegmentedColormap.from_list(
        "disc_coverage",
        ["#101522", "#24416b", "#287d8e", "#3fb8af", "#f2d16b", "#fff4c2"],
    )

    fig, ax = plt.subplots(
        figsize=(11, 10),
        dpi=100,
        constrained_layout=True,
        facecolor=background,
    )
    ax.set_facecolor(background)
    image = ax.imshow(
        coverage,
        origin="lower",
        extent=(0, SIZE, 0, SIZE),
        cmap=cmap,
        vmin=0,
        vmax=max(1, int(coverage.max())),
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_xlim(0, SIZE)
    ax.set_ylim(0, SIZE)
    ax.set_xticks(np.arange(0, SIZE + 1, 100))
    ax.set_yticks(np.arange(0, SIZE + 1, 100))
    ax.set_xlabel("x", color=foreground, fontsize=14, labelpad=10)
    ax.set_ylabel("y", color=foreground, fontsize=14, labelpad=10)
    ax.set_title(
        "6,000 Overlapping Discs — Cell Coverage",
        color=foreground,
        fontsize=18,
        pad=16,
    )
    ax.tick_params(axis="both", colors=foreground, labelsize=10)
    for spine in ax.spines.values():
        spine.set_color("#59677d")

    colourbar = fig.colorbar(
        image,
        ax=ax,
        shrink=0.82,
        pad=0.025,
        label="Number of discs covering a cell",
    )
    colourbar.set_label("Number of discs covering a cell", color=foreground, fontsize=12)
    colourbar.ax.tick_params(colors=foreground, labelsize=10)
    colourbar.outline.set_edgecolor("#59677d")

    check_figure(fig)
    fig.savefig(OUTPUT_FILE, dpi=100, facecolor=background)
    plt.close(fig)


if __name__ == "__main__":
    main()
