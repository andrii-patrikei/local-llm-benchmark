import csv
import numpy as np
import matplotlib.pyplot as plt
from llm_tools import check_figure

ROWS, COLS = 8, 5

def read_weights():
    W = np.zeros((40, 4))
    with open("weights.csv", newline="") as f:
        for r in csv.DictReader(f):
            k = int(r["node"])
            W[k] = [float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])]
    return W

def read_nodes():
    nodes = []
    with open("nodes.csv", newline="") as f:
        for r in csv.DictReader(f):
            nodes.append(int(r["node"]))
    return nodes

def read_species():
    sp = []
    with open("iris.csv", newline="") as f:
        for r in csv.DictReader(f):
            sp.append(r["Species"].strip())
    return sp

def main():
    W = read_weights()
    nodes = read_nodes()
    species = read_species()
    grid = W.reshape(ROWS, COLS, 4)

    # U-matrix: mean Euclidean distance to up/down/left/right neighbours
    U = np.zeros((ROWS, COLS))
    for r in range(ROWS):
        for c in range(COLS):
            dists = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < ROWS and 0 <= cc < COLS:
                    dists.append(np.linalg.norm(grid[r, c] - grid[rr, cc]))
            U[r, c] = np.mean(dists) if dists else 0.0

    petal = grid[:, :, 2]  # w3 = Petal.Length

    fig, axes = plt.subplots(1, 3, figsize=(12, 9), dpi=100)
    fig.subplots_adjust(left=0.06, right=0.82, top=0.88, bottom=0.12, wspace=0.45)

    # Panel 1: U-matrix
    ax = axes[0]
    im1 = ax.imshow(U, origin="upper", aspect="equal")
    ax.set_title("U-matrix", fontsize=13)
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_xticks(range(COLS)); ax.set_yticks(range(ROWS))
    ax.set_xticklabels(range(COLS)); ax.set_yticklabels(range(ROWS))
    fig.colorbar(im1, ax=ax, label="mean neighbour distance")

    # Panel 2: flowers on map
    ax = axes[1]
    rng = np.random.default_rng(12345)
    style = {
        "setosa": {"color": "tab:blue", "marker": "o", "label": "setosa"},
        "versicolor": {"color": "tab:orange", "marker": "s", "label": "versicolor"},
        "virginica": {"color": "tab:green", "marker": "^", "label": "virginica"},
    }
    # deterministic 3x3 positions within each cell, so no point hides another
    per_node_count = {}
    offsets = []
    for node in nodes:
        idx = per_node_count.get(node, 0)
        per_node_count[node] = idx + 1
        offsets.append((((idx % 3) - 1) * 0.22, (((idx // 3) % 3) - 1) * 0.22))
    for sp_name, st in style.items():
        xs, ys = [], []
        for i, node in enumerate(nodes):
            if species[i] == sp_name:
                xs.append(node % COLS + offsets[i][0])
                ys.append(node // COLS + offsets[i][1])
        ax.scatter(xs, ys, c=st["color"], marker=st["marker"],
                   s=40, edgecolors="black", linewidths=0.5, label=st["label"])
    ax.set_title("Flowers on the map", fontsize=13)
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_xlim(-0.6, COLS - 0.4)
    ax.set_ylim(ROWS - 0.6, -0.6)  # row 0 at top, matching panels 1 and 3
    ax.set_xticks(range(COLS)); ax.set_yticks(range(ROWS))
    ax.set_xticklabels(range(COLS)); ax.set_yticklabels(range(ROWS))
    ax.grid(True, color="grey", linewidth=0.4, alpha=0.5)
    # legend outside the data area
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), title="Species")

    # Panel 3: component plane (petal length)
    ax = axes[2]
    im3 = ax.imshow(petal, origin="upper", aspect="equal")
    ax.set_title("Petal length plane", fontsize=13)
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_xticks(range(COLS)); ax.set_yticks(range(ROWS))
    ax.set_xticklabels(range(COLS)); ax.set_yticklabels(range(ROWS))
    fig.colorbar(im3, ax=ax, label="petal length weight")

    check_figure(fig)
    fig.savefig("map.png")
    print("wrote map.png")

if __name__ == "__main__":
    main()
