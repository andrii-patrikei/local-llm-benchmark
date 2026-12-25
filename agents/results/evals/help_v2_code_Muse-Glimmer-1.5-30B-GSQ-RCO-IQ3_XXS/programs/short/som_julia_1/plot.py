import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from llm_tools import check_figure

NROWS, NCOLS = 8, 5

def read_weights():
    rows = []
    with open("weights.csv") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    rows.sort(key=lambda r: int(r["node"]))
    W = np.array([[float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])]
                  for r in rows])  # shape (40, 4), node order
    grid = np.zeros((NROWS, NCOLS, 4))
    for r in rows:
        grid[int(r["row"]), int(r["col"])] = [float(r["w1"]), float(r["w2"]),
                                              float(r["w3"]), float(r["w4"])]
    return W, grid

def read_nodes():
    with open("nodes.csv") as f:
        return {int(r["flower"]): int(r["node"]) for r in csv.DictReader(f)}

def read_species():
    with open("iris.csv") as f:
        return [r["Species"].strip('"') for r in csv.DictReader(f)]

def umatrix(grid):
    U = np.zeros((NROWS, NCOLS))
    for r in range(NROWS):
        for c in range(NCOLS):
            dists = []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                rr, cc = r + dr, c + dc
                if 0 <= rr < NROWS and 0 <= cc < NCOLS:
                    dists.append(np.linalg.norm(grid[r, c] - grid[rr, cc]))
            U[r, c] = np.mean(dists) if dists else 0.0
    return U

def main():
    W, grid = read_weights()
    nodes = read_nodes()
    species = read_species()

    U = umatrix(grid)
    petal = grid[:, :, 2]  # w3 = Petal.Length

    fig, axes = plt.subplots(1, 3, figsize=(12, 6))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.88, bottom=0.30,
                        wspace=0.35)

    # Panel 1: U-matrix. imshow with origin='upper': row 0 at top.
    ax = axes[0]
    im1 = ax.imshow(U, origin="upper", aspect="auto", cmap="viridis")
    ax.set_title("U-matrix")
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    ax.set_xticks(range(NCOLS)); ax.set_xticklabels(range(NCOLS))
    ax.set_yticks(range(NROWS)); ax.set_yticklabels(range(NROWS))
    fig.colorbar(im1, ax=ax)

    # Panel 2: flowers at their nodes, jittered deterministically.
    ax = axes[1]
    offsets = [(-0.32, -0.32), (-0.32, 0.0), (-0.32, 0.32),
               (0.0, -0.32), (0.0, 0.0), (0.0, 0.32),
               (0.32, -0.32), (0.32, 0.0), (0.32, 0.32)]
    per_node = {}
    styles = {
        "setosa": ("blue", "o"),
        "versicolor": ("orange", "s"),
        "virginica": ("green", "^"),
    }
    for sp in sorted(set(species)):
        color, marker = styles.get(sp, ("black", "D"))
        xs, ys = [], []
        for flower in range(150):
            if species[flower] != sp:
                continue
            node = nodes[flower]
            r, c = divmod(node, NCOLS)
            idx = per_node.get(node, 0)
            per_node[node] = idx + 1
            dx, dy = offsets[idx % len(offsets)]
            xs.append(c + dx)
            ys.append(r + dy)
        ax.scatter(xs, ys, c=color, marker=marker, s=28, label=sp,
                   edgecolors="black", linewidths=0.4)
    ax.set_title("Flowers on map")
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    ax.set_xlim(-0.5, NCOLS - 0.5)
    ax.set_ylim(NROWS - 0.5, -0.5)  # row 0 at top, as in other panels
    ax.set_xticks(range(NCOLS)); ax.set_xticklabels(range(NCOLS))
    ax.set_yticks(range(NROWS)); ax.set_yticklabels(range(NROWS))
    ax.legend(loc="upper left", bbox_to_anchor=(0.5, -0.38), ncol=3,
              title="Species")

    # Panel 3: component plane, petal length (w3).
    ax = axes[2]
    im3 = ax.imshow(petal, origin="upper", aspect="auto", cmap="viridis")
    ax.set_title("Petal length (w3)")
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    ax.set_xticks(range(NCOLS)); ax.set_xticklabels(range(NCOLS))
    ax.set_yticks(range(NROWS)); ax.set_yticklabels(range(NROWS))
    fig.colorbar(im3, ax=ax)

    check_figure(fig)
    fig.savefig("map.png", dpi=100)
    print("wrote map.png")

main()
