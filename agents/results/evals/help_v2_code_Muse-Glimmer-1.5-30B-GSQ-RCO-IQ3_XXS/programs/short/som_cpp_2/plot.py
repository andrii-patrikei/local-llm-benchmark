import csv
import math

import matplotlib.pyplot as plt
from llm_tools import check_figure

ROWS = 8
COLS = 5

def read_weights():
    weights = [[0.0] * 4 for _ in range(40)]
    with open("weights.csv", newline="") as f:
        for row in csv.DictReader(f):
            k = int(row["node"])
            weights[k] = [float(row["w1"]), float(row["w2"]),
                          float(row["w3"]), float(row["w4"])]
    return weights

def read_nodes():
    nodes = [0] * 150
    with open("nodes.csv", newline="") as f:
        for row in csv.DictReader(f):
            nodes[int(row["flower"])] = int(row["node"])
    return nodes

def read_species():
    species = []
    with open("iris.csv", newline="") as f:
        for row in csv.DictReader(f):
            species.append(row["Species"])
    return species

def main():
    weights = read_weights()
    nodes = read_nodes()
    species = read_species()

    # U-matrix: mean distance to direct (up/down/left/right) neighbours.
    u = [[0.0] * COLS for _ in range(ROWS)]
    for k in range(40):
        r, c = divmod(k, COLS)
        total = 0.0
        count = 0
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                nb = nr * COLS + nc
                d = math.sqrt(sum((weights[k][j] - weights[nb][j]) ** 2
                                  for j in range(4)))
                total += d
                count += 1
        u[r][c] = total / count if count else 0.0

    petal = [[weights[r * COLS + c][2] for c in range(COLS)]
             for r in range(ROWS)]

    style = {
        "setosa": ("tab:blue", "o"),
        "versicolor": ("tab:orange", "^"),
        "virginica": ("tab:green", "D"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=100)
    fig.subplots_adjust(left=0.05, right=0.78, bottom=0.28, top=0.90,
                        wspace=0.35)

    def setup_ax(ax, title):
        ax.set_title(title)
        ax.set_xlabel("column")
        ax.set_ylabel("row")
        ax.set_xticks(range(COLS))
        ax.set_yticks(range(ROWS))
        ax.set_xlim(-0.5, COLS - 0.5)
        ax.set_ylim(ROWS - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.grid(True, linewidth=0.5, alpha=0.4)

    # Panel 1: U-matrix
    im1 = axes[0].imshow(u, origin="upper", interpolation="nearest",
                         cmap="viridis")
    setup_ax(axes[0], "U-matrix")
    fig.colorbar(im1, ax=axes[0], label="mean distance to neighbours")

    # Panel 2: flowers on the map, jittered deterministically within cells.
    offsets = [(-0.22, -0.22), (-0.22, 0.0), (-0.22, 0.22),
               (0.0, -0.22), (0.0, 0.0), (0.0, 0.22),
               (0.22, -0.22), (0.22, 0.0), (0.22, 0.22)]
    per_node = {}
    for i, sp in enumerate(species):
        colour, marker = style[sp]
        r, c = divmod(nodes[i], COLS)
        idx = per_node.get(nodes[i], 0)
        per_node[nodes[i]] = idx + 1
        dx, dy = offsets[idx % len(offsets)]
        axes[1].plot(c + dx, r + dy, marker=marker, color=colour,
                     markersize=6, linestyle="None", markeredgewidth=0.6)
    setup_ax(axes[1], "Flowers on the map")
    handles = []
    for sp, (colour, marker) in style.items():
        handles.append(plt.Line2D([], [], color=colour, marker=marker,
                                  linestyle="None", markersize=8,
                                  label=sp))
    axes[1].legend(handles=handles, loc="upper center",
                   bbox_to_anchor=(0.5, -0.18), ncol=3, title="Species")

    # Panel 3: petal-length component plane
    im3 = axes[2].imshow(petal, origin="upper", interpolation="nearest",
                         cmap="viridis")
    setup_ax(axes[2], "Petal length component")
    fig.colorbar(im3, ax=axes[2], label="petal length weight")

    check_figure(fig)
    fig.savefig("map.png")
    plt.close(fig)

if __name__ == "__main__":
    main()
