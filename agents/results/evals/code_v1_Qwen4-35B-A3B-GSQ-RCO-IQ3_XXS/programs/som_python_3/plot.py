"""Three-panel picture of the trained self-organizing map -> map.png.

Panels: U-matrix, the 150 flowers on the map, one component plane (petal length).
All three have the same orientation (row 0 at the top) and the same row/column
ticks.
"""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from llm_tools import check_figure

N_ROWS = 8
N_COLS = 5

SPECIES = ["setosa", "versicolor", "virginica"]
COLORS = {"setosa": "#1f77b4", "versicolor": "#ff7f0e", "virginica": "#2ca02c"}
MARKERS = {"setosa": "o", "versicolor": "^", "virginica": "s"}


def read_csv(path):
    with open(path, "r") as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    header = [p.strip().strip('"') for p in lines[0].split(",")]
    rows = [[p.strip().strip('"') for p in ln.split(",")] for ln in lines[1:]]
    return header, rows


def cell_positions(m):
    """m positions inside a unit cell, on a small grid, all at least 0.85/sqrt(m) apart."""
    side = int(math.ceil(math.sqrt(m)))
    step = 0.85 / side
    start = -step * (side - 1) / 2.0
    out = []
    for i in range(m):
        out.append((start + (i % side) * step, start + (i // side) * step))
    return out


def main():
    wh, wrows = read_csv("weights.csv")
    assert wh == ["node", "row", "col", "w1", "w2", "w3", "w4"], wh
    W = np.zeros((N_ROWS, N_COLS, 4))
    for r in wrows:
        W[int(r[1]), int(r[2]), :] = [float(r[3]), float(r[4]), float(r[5]), float(r[6])]

    nh, nrows = read_csv("nodes.csv")
    assert nh == ["flower", "node"], nh
    node_of = np.array([int(r[1]) for r in nrows], dtype=int)

    ih, irows = read_csv("iris.csv")
    species = [r[4] for r in irows]

    with open("results.json") as fh:
        results = json.load(fh)

    # ---------------- U-matrix ----------------
    # mean Euclidean distance from a node's 4 weights to those of its direct
    # neighbours (up, down, left, right)
    um = np.zeros((N_ROWS, N_COLS))
    for r in range(N_ROWS):
        for c in range(N_COLS):
            ds = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < N_ROWS and 0 <= cc < N_COLS:
                    ds.append(float(np.sqrt(((W[r, c] - W[rr, cc]) ** 2).sum())))
            um[r, c] = sum(ds) / len(ds) if ds else 0.0

    fig = plt.figure(figsize=(12.0, 4.8), dpi=100)

    # panel 1: U-matrix
    ax1 = fig.add_axes([0.07, 0.16, 0.20, 0.68])
    im1 = ax1.imshow(um, cmap="viridis", origin="upper",
                     extent=(-0.5, N_COLS - 0.5, N_ROWS - 0.5, -0.5), aspect="equal")
    cb1 = fig.add_axes([0.285, 0.16, 0.022, 0.68])
    fig.colorbar(im1, cax=cb1)
    cb1.set_ylabel("U-matrix\nmean neighbour distance", fontsize=8)
    ax1.set_title("U-matrix")
    style_axes(ax1)

    # panel 2: the flowers on the map
    ax2 = fig.add_axes([0.40, 0.16, 0.20, 0.68])
    # one distinct slot per flower inside its cell, shared by all species so
    # that two flowers of different species never land on the same spot
    by_node = {}
    for i in range(len(species)):
        by_node.setdefault(int(node_of[i]), []).append(i)
    pos_of = {}
    for node, members in by_node.items():
        members.sort(key=lambda i: (SPECIES.index(species[i]), i))
        slots = cell_positions(len(members))
        for a, i in enumerate(members):
            r, c = divmod(node, N_COLS)
            pos_of[i] = (c + slots[a][0], r + slots[a][1])
    for s in SPECIES:
        idx = [i for i, sp in enumerate(species) if sp == s]
        xs = [pos_of[i][0] for i in idx]
        ys = [pos_of[i][1] for i in idx]
        ax2.scatter(xs, ys, c=COLORS[s], marker=MARKERS[s], s=40,
                    edgecolors="black", linewidths=0.4, label=s, zorder=3)
    ax2.set_xlim(-0.5, N_COLS - 0.5)
    ax2.set_ylim(N_ROWS - 0.5, -0.5)
    ax2.set_title("Flowers on the map\n(spread inside their node)")
    style_axes(ax2)

    # panel 3: component plane, petal length = w3
    ax3 = fig.add_axes([0.68, 0.16, 0.20, 0.68])
    im3 = ax3.imshow(W[:, :, 2], cmap="plasma", origin="upper",
                      extent=(-0.5, N_COLS - 0.5, N_ROWS - 0.5, -0.5), aspect="equal")
    cb3 = fig.add_axes([0.895, 0.16, 0.022, 0.68])
    fig.colorbar(im3, cax=cb3)
    cb3.set_ylabel("petal length\nweight", fontsize=8)
    ax3.set_title("Component plane: petal length")
    style_axes(ax3)

    fig.suptitle(
        "SOM on iris:  qe=%.4f   te=%.3f   nodes used=%d   purity=%.3f   max_diff=%.2e"
        % (results["qe"], results["te"], results["nodes_used"],
           results["purity"], results["max_diff"]),
        fontsize=11, y=0.97,
    )
    leg = fig.legend(loc="lower center", ncol=3, fontsize=9, frameon=False,
                     bbox_to_anchor=(0.44, 0.015), handletextpad=0.4, columnspacing=1.5)

    problems = check_figure(fig)
    fig.savefig("map.png", bbox_inches="tight", dpi=100)
    print("map.png written; check_figure problems: %d" % len(problems))


def style_axes(ax):
    """Same orientation (row 0 on top) and the same row/column ticks everywhere."""
    ax.set_xticks(np.arange(N_COLS))
    ax.set_yticks(np.arange(N_ROWS))
    ax.set_xticks(np.arange(N_COLS) - 0.5, minor=True)
    ax.set_yticks(np.arange(N_ROWS) - 0.5, minor=True)
    ax.grid(which="minor", color="0.8", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xlabel("column")
    ax.set_ylabel("row")


if __name__ == "__main__":
    main()