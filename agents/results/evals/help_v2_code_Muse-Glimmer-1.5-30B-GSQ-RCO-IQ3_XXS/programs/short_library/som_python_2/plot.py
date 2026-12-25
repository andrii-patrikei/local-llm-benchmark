import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure

ROWS = 8
COLS = 5

def load_weights():
    W = np.zeros((40, 4))
    with open("weights.csv", newline="") as f:
        for row in csv.DictReader(f):
            k = int(row["node"])
            W[k] = [float(row["w1"]), float(row["w2"]), float(row["w3"]), float(row["w4"])]
    return W

def load_nodes():
    nodes = np.zeros(150, dtype=int)
    with open("nodes.csv", newline="") as f:
        for row in csv.DictReader(f):
            nodes[int(row["flower"])] = int(row["node"])
    return nodes

def load_species():
    sp = []
    with open("iris.csv", newline="") as f:
        for row in csv.DictReader(f):
            sp.append(row["Species"].strip())
    return sp

def main():
    W = load_weights()
    nodes = load_nodes()
    species = load_species()

    # U-matrix: mean distance to direct (up/down/left/right) neighbours
    Wgrid = W.reshape(ROWS, COLS, 4)
    U = np.zeros((ROWS, COLS))
    for r in range(ROWS):
        for c in range(COLS):
            dists = []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                rr, cc = r + dr, c + dc
                if 0 <= rr < ROWS and 0 <= cc < COLS:
                    dists.append(float(np.linalg.norm(Wgrid[r, c] - Wgrid[rr, cc])))
            U[r, c] = np.mean(dists)

    fig, axes = plt.subplots(1, 3, figsize=(12, 8), dpi=95)
    fig.subplots_adjust(left=0.06, right=0.92, top=0.88, bottom=0.20, wspace=0.45)
    # Panel 1: U-matrix
    ax = axes[0]
    im0 = ax.imshow(U, origin="upper", cmap="viridis", aspect="equal")
    ax.set_title("U-matrix")
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    ax.set_xlim(-0.5, COLS - 0.5)
    ax.set_ylim(ROWS - 0.5, -0.5)  # row 0 at top
    fig.colorbar(im0, ax=ax, label="mean neighbour distance", shrink=0.85, pad=0.12)

    # Panel 2: flowers on map, jittered deterministically
    ax = axes[1]
    style = {
        "setosa": ("o", "tab:blue"),
        "versicolor": ("s", "tab:orange"),
        "virginica": ("^", "tab:green"),
    }
    rng = np.random.default_rng(2024)
    offsets = rng.uniform(-0.40, 0.40, size=(150, 2))
    for i in range(150):
        k = int(nodes[i])
        r, c = k // COLS, k % COLS
        dx, dy = offsets[i]
        marker, color = style[species[i]]
        ax.scatter(c + dx, r + dy, marker=marker, color=color, s=10, edgecolors="black", linewidths=0.3, zorder=3)
    # legend outside data, one entry per species
    handles = []
    for sp_name in ["setosa", "versicolor", "virginica"]:
        marker, color = style[sp_name]
        handles.append(plt.scatter([], [], marker=marker, color=color, edgecolors="black", linewidths=0.4, label=sp_name))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18), title="Species", ncol=3)
    ax.set_title("Flowers on map")
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    ax.set_xlim(-0.5, COLS - 0.5)
    ax.set_ylim(ROWS - 0.5, -0.5)
    ax.set_aspect("equal")

    # Panel 3: component plane, petal length = w3 (index 2)
    ax = axes[2]
    petal = Wgrid[:, :, 2]
    im2 = ax.imshow(petal, origin="upper", cmap="viridis", aspect="equal")
    ax.set_title("Component plane: petal length")
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    ax.set_xlim(-0.5, COLS - 0.5)
    ax.set_ylim(ROWS - 0.5, -0.5)
    fig.colorbar(im2, ax=ax, label="w3 (petal length)", shrink=0.85, pad=0.12)
    check_figure(fig)
    fig.savefig("map.png")
    plt.close(fig)

if __name__ == "__main__":
    main()
