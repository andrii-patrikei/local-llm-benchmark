import csv
import math

import numpy as np
import matplotlib.pyplot as plt
from llm_tools import check_figure

ROWS = 8
COLS = 5


def read_weights():
    weights = {}
    with open("weights.csv", newline="") as f:
        for row in csv.DictReader(f):
            node = int(row["node"])
            weights[node] = [float(row["w1"]), float(row["w2"]), float(row["w3"]), float(row["w4"])]
    # grid[row][col] = vector
    grid = [[None] * COLS for _ in range(ROWS)]
    for node, w in weights.items():
        grid[node // COLS][node % COLS] = w
    return grid


def read_nodes():
    nodes = []
    with open("nodes.csv", newline="") as f:
        for row in csv.DictReader(f):
            nodes.append(int(row["node"]))
    return nodes


def read_species():
    species = []
    with open("iris.csv", newline="") as f:
        for row in csv.DictReader(f):
            species.append(row["Species"])
    return species


def main():
    grid = read_weights()
    nodes = read_nodes()
    species_list = read_species()

    # U-matrix: mean Euclidean distance to direct neighbours (up/down/left/right)
    umatrix = np.zeros((ROWS, COLS), dtype=float)
    for r in range(ROWS):
        for c in range(COLS):
            dists = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < ROWS and 0 <= nc < COLS:
                    dists.append(np.linalg.norm(np.array(grid[r][c]) - np.array(grid[nr][nc])))
            umatrix[r, c] = float(np.mean(dists)) if dists else 0.0

    # component plane: petal length = w3 (third weight)
    petal = np.array([[grid[r][c][2] for c in range(COLS)] for r in range(ROWS)], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    fig.subplots_adjust(left=0.07, right=0.95, top=0.85, bottom=0.30, wspace=0.35)

    # Panel 1: U-matrix
    ax0 = axes[0]
    im0 = ax0.imshow(umatrix, origin="upper", interpolation="nearest", cmap="viridis")
    ax0.set_title("U-matrix", fontsize=13)
    ax0.set_xlabel("column")
    ax0.set_ylabel("row")
    ax0.set_xticks(range(COLS))
    ax0.set_yticks(range(ROWS))
    ax0.set_xlim(-0.5, COLS - 0.5)
    ax0.set_ylim(ROWS - 0.5, -0.5)
    fig.colorbar(im0, ax=ax0, label="mean neighbour distance")

    # Panel 2: flowers on map
    ax1 = axes[1]
    ax1.set_title("Flowers on map", fontsize=13)
    ax1.set_xlabel("column")
    ax1.set_ylabel("row")
    ax1.set_xticks(range(COLS))
    ax1.set_yticks(range(ROWS))
    ax1.set_xlim(-0.5, COLS - 0.5)
    ax1.set_ylim(ROWS - 0.5, -0.5)
    # grid background for orientation
    ax1.set_xticks(np.arange(-0.5, COLS, 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, ROWS, 1), minor=True)
    ax1.grid(which="minor", color="lightgray", linewidth=0.5)
    ax1.tick_params(which="minor", length=0)

    # group flowers by node, spread deterministically within cell
    from collections import defaultdict
    by_node = defaultdict(list)
    for flower_idx, node in enumerate(nodes):
        by_node[node].append(flower_idx)

    style = {
        "setosa": {"color": "#1f77b4", "marker": "o"},
        "versicolor": {"color": "#ff7f0e", "marker": "^"},
        "virginica": {"color": "#2ca02c", "marker": "s"},
    }
    # fallback for unexpected species
    for sp in sorted(set(species_list)):
        if sp not in style:
            style[sp] = {"color": "#9467bd", "marker": "D"}

    for node, flower_idxs in by_node.items():
        r = node // COLS
        c = node % COLS
        m = len(flower_idxs)
        side = int(math.ceil(math.sqrt(m)))
        spacing = 0.75 / side if side > 1 else 0.0
        offset = flower_idxs[:]
        for pos, flower_idx in enumerate(flower_idxs):
            gi = pos % side
            gj = pos // side
            dx = (gi - (side - 1) / 2.0) * spacing
            dy = (gj - (side - 1) / 2.0) * spacing
            sp = species_list[flower_idx]
            ax1.plot(c + dx, r + dy, marker=style[sp]["marker"],
                     color=style[sp]["color"], markersize=6, markeredgewidth=0.6,
                     markeredgecolor="white", linestyle="None")

    # legend outside the data (below axes)
    handles = []
    for sp in sorted(set(species_list), key=lambda s: (s != "setosa", s)):
        handles.append(plt.Line2D([], [], marker=style[sp]["marker"],
                                  color=style[sp]["color"], markersize=8,
                                  markeredgecolor="white", markeredgewidth=0.6,
                                  linestyle="None", label=sp))
    ax1.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.35),
               ncol=3, frameon=True, title="Species")

    # Panel 3: component plane (petal length)
    ax2 = axes[2]
    im2 = ax2.imshow(petal, origin="upper", interpolation="nearest", cmap="viridis")
    ax2.set_title("Petal length (w3)", fontsize=13)
    ax2.set_xlabel("column")
    ax2.set_ylabel("row")
    ax2.set_xticks(range(COLS))
    ax2.set_yticks(range(ROWS))
    ax2.set_xlim(-0.5, COLS - 0.5)
    ax2.set_ylim(ROWS - 0.5, -0.5)
    fig.colorbar(im2, ax=ax2, label="petal length weight")

    fig.suptitle("Self-organizing map (8 x 5)", fontsize=14)
    check_figure(fig)
    fig.savefig("map.png", dpi=100)
    print("wrote map.png")


if __name__ == "__main__":
    main()
