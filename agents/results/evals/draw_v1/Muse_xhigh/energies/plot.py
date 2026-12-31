import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm


def main():
    folder = Path(__file__).resolve().parent

    states = np.load(folder / "states.npy")
    if states.shape != (6, 201, 201):
        raise ValueError(f"states.npy has shape {states.shape}, expected (6, 201, 201)")

    energies = []
    with open(folder / "energies.csv", newline="") as f:
        for row in csv.DictReader(f):
            energies.append((int(row["n"]), float(row["energy"])))
    energies.sort(key=lambda item: item[0])
    if [n for n, _ in energies] != list(range(6)):
        raise ValueError(f"energies.csv does not contain states 0..5: {energies}")

    # Data coordinates: states[n, a, b] is at x = -8 + 0.08*b, y = -8 + 0.08*a.
    x_centres = -8.0 + 0.08 * np.arange(201)
    y_centres = -8.0 + 0.08 * np.arange(201)

    # Cell edges, half a step beyond the outermost centres, so every
    # cell is centred exactly on its data point.
    x_edges = np.concatenate((x_centres[:1] - 0.04, x_centres + 0.04))
    y_edges = np.concatenate((y_centres[:1] - 0.04, y_centres + 0.04))
    X, Y = np.meshgrid(x_edges, y_edges)

    fig, axes = plt.subplots(
        2, 3,
        figsize=(11.2, 9.2),
        dpi=100,
    )
    fig.patch.set_facecolor("#f8f6f1")

    cmap = plt.get_cmap("inferno")

    for idx, ax in enumerate(axes.flat):
        n, energy = energies[idx]
        data = np.asarray(states[n], dtype=float)
        vmax = float(data.max())

        # Each panel is scaled independently (0 to its own maximum).
        # PowerNorm with gamma=1/2 applies a square-root colour scale,
        # making faint tails visible while keeping the mapping monotonic.
        norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=vmax)

        # One number per cell; shading="flat" keeps each quad constant.
        # Z[a, b] corresponds to x_edges[b] and y_edges[a], i.e. the
        # (b, a) centre defined in the task.
        ax.pcolormesh(X, Y, data, cmap=cmap, norm=norm, shading="flat")
        ax.set_xlim(x_edges[0], x_edges[-1])
        ax.set_ylim(y_edges[0], y_edges[-1])
        ax.set_xticks([-8, -6, -4, -2, 0, 2, 4, 6, 8])
        ax.set_yticks([-8, -6, -4, -2, 0, 2, 4, 6, 8])
        ax.set_aspect("equal")
        ax.set_xlabel("x", fontsize=11)
        ax.set_ylabel("y", fontsize=11)
        ax.set_title(f"State {n}  —  E = {energy:.2f}", fontsize=13, fontweight="bold", pad=8)
        ax.tick_params(labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#333333")
            spine.set_linewidth(0.8)

    fig.suptitle(
        r"Probability densities in the potential $V(x, y) = \dfrac{x^2 y^2}{2}$",
        fontsize=18, fontweight="bold", color="#1d1d1d", y=0.97,
    )
    fig.text(
        0.5, 0.025,
        "Each panel is scaled independently to its own maximum; the colour scale uses $\\sqrt{\\rho}$ "
        "so faint tails remain visible.",
        ha="center", fontsize=9.5, color="#666666",
    )

    fig.subplots_adjust(left=0.07, right=0.985, top=0.87, bottom=0.09, wspace=0.16, hspace=0.32)
    fig.savefig(folder / "energies.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
