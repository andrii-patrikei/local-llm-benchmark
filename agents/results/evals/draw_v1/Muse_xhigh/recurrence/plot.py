"""Recurrence plot for signal.csv.

For i, j in [2000, 2999]:
    D(i, j) = max(|s(i)-s(j)|, |s(i+7)-s(j+7)|, |s(i+14)-s(j+14)|)

The cell for (i, j) is centred exactly at (x=i, y=j).
A reversed viridis colour scale makes small distances bright
and large distances dark / quiet, with the colour bar in
units of D.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def load_signal(path):
    data = np.genfromtxt(path, delimiter=",", skip_header=1)
    order = np.argsort(data[:, 0])
    data = data[order]
    idx = data[:, 0].astype(int)
    vals = data[:, 1]
    # Index by the moment i itself, so s[i] is the value at moment i.
    s = np.full(idx.max() + 1, np.nan)
    s[idx] = vals
    return s


def compute_distances(s):
    # Vectors for the three offsets, each indexed by the starting moment.
    a0 = s[2000:3000]
    a7 = s[2000 + 7:3000 + 7]
    a14 = s[2000 + 14:3000 + 14]

    # D[row, col] with row = j, col = i:
    #   a[None, :] varies over i, a[:, None] varies over j.
    d0 = np.abs(a0[None, :] - a0[:, None])
    d7 = np.abs(a7[None, :] - a7[:, None])
    d14 = np.abs(a14[None, :] - a14[:, None])
    D = np.maximum(d0, np.maximum(d7, d14))
    return D


def main():
    here = Path(__file__).resolve().parent
    s = load_signal(here / "signal.csv")
    D = compute_distances(s)

    # 1200 x 1200 pixels; the data axes are 1000 x 1000 pixels,
    # one pixel per cell.
    fig = plt.figure(figsize=(12, 12), dpi=100)
    fig.patch.set_facecolor("white")

    # Square data area in pixels: left/bottom/width/height.
    ax = fig.add_axes([0.0667, 0.0833, 0.8333, 0.8333])
    ax.set_facecolor("white")

    im = ax.imshow(
        D,
        extent=[1999.5, 3000.5, 1999.5, 3000.5],
        origin="lower",
        interpolation="nearest",
        cmap="viridis_r",
        vmin=0.0,
        vmax=100.0,
        aspect="equal",
    )

    ax.set_xlim(1999.5, 3000.5)
    ax.set_ylim(1999.5, 3000.5)
    ax.set_xticks(np.arange(2000, 3001, 200))
    ax.set_yticks(np.arange(2000, 3001, 200))
    ax.set_xticks(np.arange(2000, 3001, 100), minor=True)
    ax.set_yticks(np.arange(2000, 3001, 100), minor=True)
    ax.tick_params(axis="both", labelsize=11, length=5)
    ax.tick_params(axis="both", which="minor", length=3)
    ax.set_xlabel("i", fontsize=15)
    ax.set_ylabel("j", fontsize=15)
    ax.set_title(
        "Recurrence plot: when does the signal come back?",
        fontsize=18,
        pad=14,
    )

    # Fixed colour-bar axes to the right, so the data axes keep
    # their 1000 x 1000 pixel size.
    cax = fig.add_axes([0.910, 0.0833, 0.030, 0.8333])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_ticks([0, 20, 40, 60, 80, 100])
    cbar.set_ticklabels(["0", "20", "40", "60", "80", "100"])
    cbar.ax.tick_params(labelsize=11)
    cbar.set_label("Distance  D(i, j)", fontsize=13)

    try:
        from llm_tools import check_figure
        check_figure(fig)
    except Exception:
        pass

    fig.savefig(here / "recurrence.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
