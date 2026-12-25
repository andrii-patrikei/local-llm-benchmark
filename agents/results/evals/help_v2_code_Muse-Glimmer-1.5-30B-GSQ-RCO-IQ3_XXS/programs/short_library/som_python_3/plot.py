import csv
import numpy as np
import matplotlib.pyplot as plt
from llm_tools import check_figure

ROWS, COLS = 8, 5

def read_weights():
    W = np.zeros((40, 4))
    with open("weights.csv", newline="") as f:
        for row in csv.DictReader(f):
            k = int(row["node"])
            W[k] = [float(row["w1"]), float(row["w2"]), float(row["w3"]), float(row["w4"])]
    return W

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
            species.append(row["Species"].strip())
    return species

def main():
    W = read_weights()
    nodes = read_nodes()
    species = read_species()

    # Reshape to grid (row, col, feature)
    grid = W.reshape(ROWS, COLS, 4)

    # U-matrix: mean distance to up/down/left/right neighbours
    U = np.zeros((ROWS, COLS))
    for r in range(ROWS):
        for c in range(COLS):
            dists = []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < ROWS and 0 <= nc < COLS:
                    dists.append(float(np.linalg.norm(grid[r, c] - grid[nr, nc])))
            U[r, c] = np.mean(dists)

    petal = grid[:, :, 2]  # w3 = Petal.Length

    fig, axes = plt.subplots(1, 3, figsize=(12, 8), dpi=100)
    fig.subplots_adjust(left=0.06, right=0.92, bottom=0.12, top=0.88, wspace=0.45)

    # Common axis setup
    for ax in axes:
        ax.set_xlim(-0.5, COLS - 0.5)
        ax.set_ylim(ROWS - 0.5, -0.5)  # row 0 at top
        ax.set_xticks(range(COLS))
        ax.set_yticks(range(ROWS))
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")

    # Panel 1: U-matrix
    im1 = axes[0].imshow(U, origin="upper", interpolation="nearest")
    axes[0].set_title("U-matrix")
    fig.colorbar(im1, ax=axes[0], label="Mean distance to neighbours")

    # Panel 2: flowers on map, placed on a deterministic 3x3 sub-grid within each cell
    offsets = [-0.28, 0.0, 0.28]
    counts_per_node = {}
    style = {
        "setosa": ("o", "#1f77b4"),
        "versicolor": ("s", "#ff7f0e"),
        "virginica": ("^", "#2ca02c"),
    }
    for sp in ["setosa", "versicolor", "virginica"]:
        xs, ys = [], []
        for i, s in enumerate(species):
            if s != sp:
                continue
            node = nodes[i]
            j = counts_per_node.get(node, 0)
            counts_per_node[node] = j + 1
            xs.append((node % COLS) + offsets[j % 3])
            ys.append((node // COLS) + offsets[(j // 3) % 3])
        marker, color = style[sp]
        axes[1].scatter(xs, ys, marker=marker, color=color, s=45, linewidths=0.6, edgecolors="black", label=sp)
    axes[1].set_title("Flowers on the map")
    # Legend outside the data area
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), title="Species")

    # Panel 3: component plane (petal length)
    im3 = axes[2].imshow(petal, origin="upper", interpolation="nearest")
    axes[2].set_title("Petal length (w3)")
    fig.colorbar(im3, ax=axes[2], label="Weight (z-scored petal length)")

    fig.suptitle("Self-organizing map (8 x 5)")
    check_figure(fig)
    fig.savefig("map.png")
    plt.close(fig)

if __name__ == "__main__":
    main()
