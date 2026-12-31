import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


def read_signal(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    indices = np.array([int(row["i"]) for row in rows], dtype=int)
    values = np.array([float(row["s"]) for row in rows], dtype=float)
    if len(rows) != 1014 or not np.array_equal(indices, np.arange(2000, 3014)):
        raise ValueError("Expected signal.csv to contain i = 2000, ..., 3013")
    return values


def distance_grid(values):
    # Each row is j and each column is i.  The three slices represent
    # s(k), s(k+7), and s(k+14) for k = 2000, ..., 2999.
    at_zero = values[0:1000]
    at_seven = values[7:1007]
    at_fourteen = values[14:1014]
    return np.maximum(
        np.abs(at_zero[None, :] - at_zero[:, None]),
        np.maximum(
            np.abs(at_seven[None, :] - at_seven[:, None]),
            np.abs(at_fourteen[None, :] - at_fourteen[:, None]),
        ),
    )


def main():
    folder = Path(__file__).resolve().parent
    values = read_signal(folder / "signal.csv")
    distances = distance_grid(values)

    # A dark, reverse-magma scale makes close approaches bright and distant
    # states dark.  The plotted numbers remain the actual distances.
    background = "#0b1020"
    foreground = "#e8edf7"
    plt.rcParams.update({
        "figure.facecolor": background,
        "axes.facecolor": background,
        "savefig.facecolor": background,
        "text.color": foreground,
        "axes.labelcolor": foreground,
        "xtick.color": foreground,
        "ytick.color": foreground,
        "axes.titlecolor": foreground,
    })

    fig, ax = plt.subplots(figsize=(12, 12), dpi=100, constrained_layout=True)
    image = ax.imshow(
        distances,
        origin="lower",
        extent=(1999.5, 2999.5, 1999.5, 2999.5),
        cmap="magma_r",
        norm=Normalize(vmin=0, vmax=100),
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_xlim(1999.5, 2999.5)
    ax.set_ylim(1999.5, 2999.5)
    ticks = np.arange(2000, 3000, 100)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("i (signal index)", fontsize=14, labelpad=12)
    ax.set_ylabel("j (signal index)", fontsize=14, labelpad=12)
    ax.set_title("Recurrence plot: when does the signal return?", fontsize=18, pad=16)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_color("#71809b")
        spine.set_linewidth(0.8)

    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.025)
    colorbar.set_label("Distance D(i, j)  (smaller = brighter)", fontsize=12)
    colorbar.ax.tick_params(labelsize=10, colors=foreground)
    colorbar.outline.set_edgecolor("#71809b")

    # Check the figure before writing the requested PNG.
    from llm_tools import check_figure
    check_figure(fig)
    fig.savefig(folder / "recurrence.png", dpi=100, facecolor=background)
    plt.close(fig)


if __name__ == "__main__":
    main()
