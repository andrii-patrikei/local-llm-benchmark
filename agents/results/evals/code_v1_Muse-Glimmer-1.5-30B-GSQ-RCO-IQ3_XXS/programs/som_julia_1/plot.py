import csv
import json
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from llm_tools import check_figure

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

weights = read_csv("weights.csv")
nodes_rows = read_csv("nodes.csv")
iris = read_csv("iris.csv")

# Weights matrix W[row, col, feature], feature order w1..w4.
W = np.zeros((8, 5, 4))
for r in weights:
    row, col = int(r["row"]), int(r["col"])
    W[row, col] = [float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])]

# U-matrix: mean Euclidean distance to up/down/left/right neighbours.
U = np.zeros((8, 5))
for i in range(8):
    for j in range(5):
        dists = []
        for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ni, nj = i + di, j + dj
            if 0 <= ni < 8 and 0 <= nj < 5:
                dists.append(float(np.linalg.norm(W[i, j] - W[ni, nj])))
        U[i, j] = np.mean(dists) if dists else 0.0

# Flowers: node per flower, deterministic jitter inside the cell.
# Within each node, flowers are placed on a 3x3 sub-grid, so none coincide.
counts = {}
flower_xy = []
for idx, r in enumerate(nodes_rows):
    node = int(r["node"])
    row, col = node // 5, node % 5
    k = counts.get(node, 0)
    counts[node] = k + 1
    dx = ((k % 3) - 1) * 0.18
    dy = (((k // 3) % 3) - 1) * 0.18
    flower_xy.append((col + dx, row + dy))

species_style = {
    "setosa": ("blue", "o"),
    "versicolor": ("orange", "^"),
    "virginica": ("green", "D"),
}

fig, axes = plt.subplots(1, 3, figsize=(11, 6), dpi=100)
fig.suptitle("Self-organizing map of Iris (8 x 5)", fontsize=14)

# Panel 1: U-matrix
ax = axes[0]
im = ax.imshow(U, origin="upper", vmin=np.min(U), vmax=np.max(U))
ax.set_title("U-matrix")
ax.set_xlabel("Column")
ax.set_ylabel("Row")
ax.set_xticks(range(5))
ax.set_yticks(range(8))
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(7.5, -0.5)
fig.colorbar(im, ax=ax, label="Mean distance to neighbours")

# Panel 2: flowers on the map
ax = axes[1]
for sp in ["setosa", "versicolor", "virginica"]:
    xs = [flower_xy[i][0] for i, r in enumerate(iris) if r["Species"] == sp]
    ys = [flower_xy[i][1] for i, r in enumerate(iris) if r["Species"] == sp]
    colour, marker = species_style[sp]
    ax.scatter(xs, ys, c=colour, marker=marker, s=30, edgecolors="black",
               linewidths=0.5, label=sp)
ax.set_title("Flowers on the map")
ax.set_xlabel("Column")
ax.set_ylabel("Row")
ax.set_xticks(range(5))
ax.set_yticks(range(8))
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(7.5, -0.5)
ax.grid(True, linestyle="--", alpha=0.4)
# Legend outside the data area (to the right of this panel).
ax.legend(loc="center left", bbox_to_anchor=(1.05, 0.5), title="Species")

# Panel 3: component plane for petal length (w3)
ax = axes[2]
im = ax.imshow(W[:, :, 2], origin="upper")
ax.set_title("Petal length")
ax.set_xlabel("Column")
ax.set_ylabel("Row")
ax.set_xticks(range(5))
ax.set_yticks(range(8))
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(7.5, -0.5)
fig.colorbar(im, ax=ax, label="Weight (petal length)")

fig.tight_layout(rect=[0, 0, 0.92, 0.95])
check_figure(fig)
fig.savefig("map.png")
print("Wrote map.png")
