import csv
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from llm_tools import check_figure

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

weights = read_csv("weights.csv")
nodes = read_csv("nodes.csv")
iris = read_csv("iris.csv")

NROW, NCOL = 8, 5
W = np.zeros((40, 4))
for r in weights:
    W[int(r["node"])] = [float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])]
grid = W.reshape(NROW, NCOL, 4)  # row-major: node k -> (k//5, k%5)

# U-matrix: mean Euclidean distance to direct neighbours (up/down/left/right)
U = np.zeros((NROW, NCOL))
for i in range(NROW):
    for j in range(NCOL):
        dists = []
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < NROW and 0 <= nj < NCOL:
                dists.append(np.linalg.norm(grid[i, j] - grid[ni, nj]))
        U[i, j] = np.mean(dists) if dists else 0.0

petal = grid[:, :, 2]  # w3 = petal length

species_style = {
    "setosa": ("blue", "o"),
    "versicolor": ("orange", "^"),
    "virginica": ("green", "s"),
}
# Fallback for any unexpected species label
for r in iris:
    if r["Species"] not in species_style:
        species_style[r["Species"]] = ("purple", "D")

bmu_of = {int(r["flower"]): int(r["node"]) for r in nodes}

# Deterministic spread within each cell: flowers sharing a node are laid out
# on a small sub-grid centred on the cell, so no two points coincide.
positions = {}
totals = {}
for idx, r in enumerate(iris):
    node = bmu_of[idx]
    totals[node] = totals.get(node, 0) + 1
seen = {}
for idx, r in enumerate(iris):
    node = bmu_of[idx]
    k = seen.get(node, 0)
    seen[node] = k + 1
    total = totals[node]
    cols = int(math.ceil(math.sqrt(total)))
    rows_g = int(math.ceil(total / cols)) if cols else 1
    dx = ((k % cols) - (cols - 1) / 2.0) * 0.18
    dy = ((k // cols) - (rows_g - 1) / 2.0) * 0.18
    row, col = node // NCOL, node % NCOL
    positions[idx] = (col + dx, row + dy)

fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
# Row 0 at the top in every panel; axes labelled by row and column numbers.
for ax in axes:
    ax.set_xlim(-0.5, NCOL - 0.5)
    ax.set_ylim(NROW - 0.5, -0.5)  # inverted y: row 0 on top
    ax.set_xticks(range(NCOL))
    ax.set_yticks(range(NROW))
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_aspect("equal")

# Panel 1: U-matrix
im1 = axes[0].imshow(U, origin="upper", interpolation="nearest")
axes[0].set_title("U-matrix")
fig.colorbar(im1, ax=axes[0], label="mean neighbour distance")

# Panel 2: flowers on the map
for idx, r in enumerate(iris):
    x, y = positions[idx]
    colour, marker = species_style[r["Species"]]
    axes[1].scatter(x, y, color=colour, marker=marker, s=28, edgecolors="black", linewidths=0.3)
axes[1].set_title("Flowers on the map")
legend_handles = [
    Line2D([], [], marker=species_style[name][1], color="black", markerfacecolor=species_style[name][0],
           markeredgecolor="black", markersize=7, label=name)
    for name in ["setosa", "versicolor", "virginica"] if name in species_style
]
axes[1].legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.08, 1.12), title="Species")

# Panel 3: petal-length component plane
im3 = axes[2].imshow(petal, origin="upper", interpolation="nearest")
axes[2].set_title("Petal length (w3)")
fig.colorbar(im3, ax=axes[2], label="weight")

fig.tight_layout()
check_figure(fig)
fig.savefig("map.png", dpi=100)  # 1200 x 460 pixels
print("wrote map.png")
