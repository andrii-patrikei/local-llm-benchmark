import csv
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

def main():
    weights = read_csv("weights.csv")
    nodes_rows = read_csv("nodes.csv")
    iris = read_csv("iris.csv")

    nrows, ncols = 8, 5
    W = np.zeros((nrows, ncols, 4))
    for r in weights:
        W[int(r["row"]), int(r["col"])] = [float(r[f"w{j}"]) for j in range(1, 5)]

    # U-matrix: mean Euclidean distance to direct (up/down/left/right) neighbours
    U = np.zeros((nrows, ncols))
    for r in range(nrows):
        for c in range(ncols):
            dists = []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                rr, cc = r + dr, c + dc
                if 0 <= rr < nrows and 0 <= cc < ncols:
                    dists.append(np.linalg.norm(W[r, c] - W[rr, cc]))
            U[r, c] = np.mean(dists)

    best = [int(r["node"]) for r in nodes_rows]
    species = [r["Species"] for r in iris]
    by_node = {}
    for i, node in enumerate(best):
        by_node.setdefault(node, []).append(i)

    # deterministic spread inside each cell: small centred grid per node
    pos = {}
    for node, idxs in by_node.items():
        r, c = divmod(node, ncols)
        n = len(idxs)
        cn = math.ceil(math.sqrt(n))
        rn = math.ceil(n / cn)
        sx = 0.7 / cn
        sy = 0.7 / rn
        for k, i in enumerate(sorted(idxs)):
            ix, iy = k % cn, k // cn
            pos[i] = (c + (ix - (cn - 1) / 2.0) * sx,
                       r + (iy - (rn - 1) / 2.0) * sy)

    style = {
        "setosa": ("#1f77b4", "o"),
        "versicolor": ("#ff7f0e", "^"),
        "virginica": ("#2ca02c", "s"),
    }
    order_species = ["setosa", "versicolor", "virginica"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), gridspec_kw={"wspace": 1.15})
    fig.suptitle("Self-organizing map (8 x 5) trained on Iris", fontsize=13)

    # Panel 1: U-matrix
    im0 = axes[0].imshow(U, origin="upper", cmap="viridis")
    axes[0].set_title("U-matrix")
    axes[0].set_xlabel("column")
    axes[0].set_ylabel("row")
    axes[0].set_xticks(range(ncols))
    axes[0].set_yticks(range(nrows))
    fig.colorbar(im0, ax=axes[0], label="mean neighbour distance")

    # Panel 2: flowers at their best node
    ax = axes[1]
    for sp in order_species:
        xs = [pos[i][0] for i, s in enumerate(species) if s == sp]
        ys = [pos[i][1] for i, s in enumerate(species) if s == sp]
        color, marker = style[sp]
        ax.scatter(xs, ys, c=color, marker=marker, s=28, edgecolors="white",
                   linewidths=0.4, label=sp)
    ax.set_title("Flowers at their best node")
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_xticks(range(ncols))
    ax.set_yticks(range(nrows))
    ax.set_xlim(-0.5, ncols - 0.5)
    ax.set_ylim(nrows - 0.5, -0.5)  # row 0 at top, same as imshow
    ax.grid(True, color="grey", linewidth=0.3, alpha=0.4)
    ax.legend(title="Species", loc="center left", bbox_to_anchor=(1.02, 0.5))

    # Panel 3: petal-length component plane (w3)
    im2 = axes[2].imshow(W[:, :, 2], origin="upper", cmap="viridis")
    axes[2].set_title("Petal length plane")
    axes[2].set_xlabel("column")
    axes[2].set_ylabel("row")
    axes[2].set_xticks(range(ncols))
    axes[2].set_yticks(range(nrows))
    fig.colorbar(im2, ax=axes[2], label="petal length weight (z-scored)")

    check_figure(fig)
    fig.savefig("map.png", dpi=100)
    plt.close(fig)

if __name__ == "__main__":
    main()
