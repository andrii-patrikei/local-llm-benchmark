import csv
import numpy as np
import matplotlib.pyplot as plt
from llm_tools import check_figure

ROWS, COLS = 8, 5

def read_weights():
    rows = []
    with open("weights.csv", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    rows.sort(key=lambda r: int(r["node"]))
    W = np.array([[float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])]
                  for r in rows], dtype=float)
    return W

def read_nodes():
    nodes = [None] * 150
    with open("nodes.csv", newline="") as f:
        for r in csv.DictReader(f):
            nodes[int(r["flower"])] = int(r["node"])
    return nodes

def read_species():
    sp = []
    with open("iris.csv", newline="") as f:
        for r in csv.DictReader(f):
            sp.append(r["Species"].strip('"'))
    return sp

def main():
    W = read_weights()
    nodes = read_nodes()
    species = read_species()

    # U-matrix: mean distance to direct (up/down/left/right) neighbours
    U = np.zeros((ROWS, COLS))
    for k in range(40):
        r, c = k // COLS, k % COLS
        neigh = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                neigh.append(nr * COLS + nc)
        U[r, c] = np.mean([np.linalg.norm(W[k] - W[n]) for n in neigh])

    petal = W[:, 2].reshape(ROWS, COLS)

    style = {
        "setosa": ("tab:blue", "o"),
        "versicolor": ("tab:orange", "^"),
        "virginica": ("tab:green", "s"),
    }

    # Deterministic spread within each cell: grid offset per node counter
    counters = {}
    xs, ys, cols, markers = [], [], [], []
    for flower, node in enumerate(nodes):
        cnt = counters.get(node, 0)
        counters[node] = cnt + 1
        dx = ((cnt % 5) - 2) * 0.13
        dy = (((cnt // 5) % 5) - 2) * 0.13
        xs.append((node % COLS) + dx)
        ys.append((node // COLS) + dy)
        color, marker = style[species[flower]]
        cols.append(color)
        markers.append(marker)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    xedges = np.arange(COLS + 1) - 0.5
    yedges = np.arange(ROWS + 1) - 0.5

    # Panel 1: U-matrix
    im0 = axes[0].pcolormesh(xedges, yedges, U, shading="flat")
    axes[0].set_title("U-matrix")
    axes[0].set_xlabel("Column")
    axes[0].set_ylabel("Row")
    axes[0].set_xticks(range(COLS))
    axes[0].set_yticks(range(ROWS))
    axes[0].invert_yaxis()
    fig.colorbar(im0, ax=axes[0], label="Mean neighbour distance")

    # Panel 2: flowers on map
    for sp_name, (color, marker) in style.items():
        idx = [i for i, s in enumerate(species) if s == sp_name]
        axes[1].scatter([xs[i] for i in idx], [ys[i] for i in idx],
                        c=color, marker=marker, s=45, edgecolors="black",
                        linewidths=0.4, label=sp_name)
    axes[1].set_title("Flowers on the map")
    axes[1].set_xlabel("Column")
    axes[1].set_ylabel("Row")
    axes[1].set_xticks(range(COLS))
    axes[1].set_yticks(range(ROWS))
    axes[1].set_xlim(-0.5, COLS - 0.5)
    axes[1].set_ylim(ROWS - 0.5, -0.5)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), title="Species")

    # Panel 3: petal length component plane
    im2 = axes[2].pcolormesh(xedges, yedges, petal, shading="flat")
    axes[2].set_title("Petal length")
    axes[2].set_xlabel("Column")
    axes[2].set_ylabel("Row")
    axes[2].set_xticks(range(COLS))
    axes[2].set_yticks(range(ROWS))
    axes[2].invert_yaxis()
    fig.colorbar(im2, ax=axes[2], label="Petal length (z-scored)")

    fig.tight_layout()
    check_figure(fig)
    fig.savefig("map.png", dpi=100)
    plt.close(fig)

if __name__ == "__main__":
    main()
