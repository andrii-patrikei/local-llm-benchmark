import numpy as np
import matplotlib.pyplot as plt
from llm_tools import check_figure

# Read inputs / outputs
import csv
with open("iris.csv") as fh:
    reader = csv.DictReader(fh)
    species = []
    for row in reader:
        species.append(row["Species"])

w = np.loadtxt("weights.csv", delimiter=",", skiprows=1,
               usecols=(0, 1, 2, 3, 4, 5, 6))
nodes = np.loadtxt("nodes.csv", delimiter=",", skiprows=1,
                   usecols=(0, 1), dtype=int)

node_id = w[:, 0].astype(int)
rows = w[:, 1].astype(int)
cols = w[:, 2].astype(int)
W = w[:, 3:7]  # 40 x 4, indexed by node id

# Reshape to grid: grid[row, col] = node id
grid = np.empty((8, 5), dtype=int)
for i, k in enumerate(node_id):
    grid[rows[i], cols[i]] = k

# ---- U-matrix: mean distance to direct (up/down/left/right) neighbours ----
U = np.zeros((8, 5))
for r in range(8):
    for c in range(5):
        k = grid[r, c]
        dists = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 8 and 0 <= nc < 5:
                dists.append(np.linalg.norm(W[k] - W[grid[nr, nc]]))
        U[r, c] = np.mean(dists) if dists else 0.0

# ---- Component plane: petal length = w3 (3rd measurement) ----
comp = np.zeros((8, 5))
for r in range(8):
    for c in range(5):
        comp[r, c] = W[grid[r, c], 2]

# ---- Flowers on the map ----
flower_nodes = nodes[:, 1]  # best node per flower 0..149
# Deterministic jitter within the cell: flowers sharing a node are placed
# on a small fixed grid of offsets, so no two points in a cell coincide.
from collections import defaultdict
_rank = {}
_by_node = defaultdict(list)
for f, k in enumerate(flower_nodes):
    _rank[f] = len(_by_node[k])
    _by_node[k].append(f)
def jitter(f, axis):
    rank = _rank[f]
    n_in_node = len(_by_node[flower_nodes[f]])
    grid_n = 3 if n_in_node <= 9 else 4
    spacing = 0.7 / grid_n if grid_n == 4 else 0.22
    # offsets centred on the cell, in [-0.35, 0.35]
    coord = ((rank % grid_n) - (grid_n - 1) / 2.0) * spacing
    if axis == "x":
        return coord
    return ((rank // grid_n) - (grid_n - 1) / 2.0) * spacing

style = {
    "setosa":      {"color": "tab:blue",   "marker": "o"},
    "versicolor":  {"color": "tab:orange", "marker": "^"},
    "virginica":   {"color": "tab:green",  "marker": "s"},
}

fig, axes = plt.subplots(1, 3, figsize=(11, 9))
fig.subplots_adjust(left=0.07, right=0.88, top=0.92, bottom=0.30,
                    wspace=0.5)

X = np.arange(6)  # 0..5 edges
Y = np.arange(9)  # 0..8 edges

# Panel 1: U-matrix
ax = axes[0]
im = ax.pcolormesh(X, Y, U, shading="flat", cmap="viridis")
ax.set_title("U-matrix")
ax.set_xlabel("column")
ax.set_ylabel("row")
ax.set_xticks(range(5))
ax.set_yticks(range(8))
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(-0.5, 7.5)
fig.colorbar(im, ax=ax, pad=0.18, label="neighbour distance")

# Panel 2: flowers on the map
ax = axes[1]
# faint cell grid
for r in range(8):
    for c in range(5):
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1,
                                   facecolor="#dddddd", edgecolor="white",
                                   linewidth=0.5, zorder=0))
for sp, st in style.items():
    xs, ys = [], []
    for f, sp_f in enumerate(species):
        if sp_f != sp:
            continue
        k = flower_nodes[f]
        r, c = rows[k], cols[k]
        xs.append(c + jitter(f, "x"))
        ys.append(r + jitter(f, "y"))
    ax.scatter(xs, ys, color=st["color"], marker=st["marker"],
               s=45, edgecolors="white", linewidths=0.5, zorder=3,
               label=sp)
ax.set_title("Flowers on the map")
ax.set_xlabel("column")
ax.set_ylabel("row")
ax.set_xticks(range(5))
ax.set_yticks(range(8))
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(-0.5, 7.5)
ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.12), title="Species")

# Panel 3: component plane (petal length)
ax = axes[2]
im2 = ax.pcolormesh(X, Y, comp, shading="flat", cmap="viridis")
ax.set_title("Petal length (component plane)")
ax.set_xlabel("column")
ax.set_ylabel("row")
ax.set_xticks(range(5))
ax.set_yticks(range(8))
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(-0.5, 7.5)
fig.colorbar(im2, ax=ax, pad=0.18, label="petal length weight")

check_figure(fig)
fig.savefig("map.png", dpi=100)
print("saved map.png")
