import csv
import math
import numpy as np
import matplotlib.pyplot as plt

# Read inputs / outputs
iris = list(csv.DictReader(open("iris.csv")))
weights = list(csv.DictReader(open("weights.csv")))
nodes = list(csv.DictReader(open("nodes.csv")))

n_rows, n_cols = 8, 5
# W[k] in node order 0..39, grid[row][col] = node row*5+col
W = np.array([[float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])]
              for r in weights], dtype=float)
grid = np.empty((n_rows, n_cols, 4), dtype=float)
for k, r in enumerate(weights):
    grid[int(r["row"]), int(r["col"])] = W[k]

# U-matrix: mean Euclidean distance to direct (up/down/left/right) neighbours
U = np.empty((n_rows, n_cols), dtype=float)
for i in range(n_rows):
    for j in range(n_cols):
        dists = []
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < n_rows and 0 <= nj < n_cols:
                dists.append(np.linalg.norm(grid[i, j] - grid[ni, nj]))
        U[i, j] = float(np.mean(dists)) if dists else 0.0

petal = grid[:, :, 2]  # w3 = Petal.Length

node_of = {int(r["flower"]): int(r["node"]) for r in nodes}

# Deterministic jitter within each cell so no flower hides another.
rng = np.random.default_rng(42)
jitter = rng.uniform(-0.35, 0.35, size=(150, 2))  # (col_offset, row_offset)

style = {
    "setosa":      {"color": "tab:blue",   "marker": "o"},
    "versicolor":  {"color": "tab:orange", "marker": "^"},
    "virginica":   {"color": "tab:green",  "marker": "s"},
}

fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), dpi=100)
ax_u, ax_sc, ax_p = axes

def common_axes(ax, title):
    ax.set_title(title)
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_xticks(range(n_cols))
    ax.set_yticks(range(n_rows))
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)  # row 0 at top, same orientation
    ax.grid(True, color="white", linewidth=0.5)

# Panel 1: U-matrix
im1 = ax_u.imshow(U, origin="upper", extent=(-0.5, n_cols - 0.5,
                                             n_rows - 0.5, -0.5))
common_axes(ax_u, "U-matrix")
fig.colorbar(im1, ax=ax_u, label="mean distance to neighbours")

# Panel 2: flowers on the map
for species in ["setosa", "versicolor", "virginica"]:
    xs, ys = [], []
    for i, r in enumerate(iris):
        if r["Species"] != species:
            continue
        node = node_of[i]
        xs.append(node % n_cols + jitter[i, 0])
        ys.append(node // n_cols + jitter[i, 1])
    ax_sc.scatter(xs, ys, s=30, **style[species], label=species,
                  edgecolors="black", linewidths=0.4, zorder=3)
common_axes(ax_sc, "Flowers on the map")
# Legend outside the data area
ax_sc.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), title="Species")

# Panel 3: petal-length component plane
im3 = ax_p.imshow(petal, origin="upper", extent=(-0.5, n_cols - 0.5,
                                                n_rows - 0.5, -0.5))
common_axes(ax_p, "Petal length (w3)")
fig.colorbar(im3, ax=ax_p, label="weight (z-scored petal length)")

fig.tight_layout()
fig.savefig("map.png")
