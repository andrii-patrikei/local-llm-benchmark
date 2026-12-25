import numpy as np
import matplotlib.pyplot as plt
import csv
from llm_tools import check_figure

# weights.csv: node,row,col,w1,w2,w3,w4
rows_w, cols_w, w = [], [], []
with open("weights.csv") as f:
    reader = csv.DictReader(f)
    for r in reader:
        rows_w.append(int(r["row"]))
        cols_w.append(int(r["col"]))
        w.append([float(r[f"w{i}"]) for i in range(1, 5)])
W = np.array(w)  # 40 x 4, node order 0..39
nrows, ncols = 8, 5
Wgrid = np.empty((nrows, ncols, 4))
for k in range(40):
    Wgrid[rows_w[k], cols_w[k]] = W[k]

# nodes.csv: flower,node
assign = []
with open("nodes.csv") as f:
    reader = csv.DictReader(f)
    for r in reader:
        assign.append(int(r["node"]))
assign = np.array(assign)

# iris.csv species
species = []
with open("iris.csv") as f:
    reader = csv.DictReader(f)
    for r in reader:
        species.append(r["Species"])
species = np.array(species)

# U-matrix: mean Euclidean distance to direct neighbours (up/down/left/right)
U = np.empty((nrows, ncols))
for r in range(nrows):
    for c in range(ncols):
        dists = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            rr, cc = r + dr, c + dc
            if 0 <= rr < nrows and 0 <= cc < ncols:
                dists.append(np.linalg.norm(Wgrid[r, c] - Wgrid[rr, cc]))
        U[r, c] = np.mean(dists)

petal = Wgrid[:, :, 2]  # w3 = Petal.Length

fig, axes = plt.subplots(1, 3, figsize=(11, 6), dpi=100)
fig.subplots_adjust(left=0.08, right=0.82, top=0.88, bottom=0.12, wspace=0.55)

def setup_grid_ax(ax, title):
    ax.set_title(title)
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_xticks(range(ncols))
    ax.set_yticks(range(nrows))
    ax.set_xlim(-0.5, ncols - 0.5)
    ax.set_ylim(nrows - 0.5, -0.5)  # row 0 at top, like imshow origin='upper'
    ax.grid(True, color="white", linewidth=0.5)

# Panel 1: U-matrix
ax0 = axes[0]
im0 = ax0.imshow(U, origin="upper", vmin=np.min(U), vmax=np.max(U), cmap="viridis")
setup_grid_ax(ax0, "U-matrix")
fig.colorbar(im0, ax=ax0, label="mean distance")

# Panel 2: flowers on map, jittered deterministically
ax1 = axes[1]
setup_grid_ax(ax1, "Flowers on map")
style = {
    "setosa": ("blue", "o"),
    "versicolor": ("orange", "^"),
    "virginica": ("green", "D"),
}
# Deterministic 3x3 sub-grid jitter within each cell, by flower order per node,
# so no two flowers in the same cell share a position (max 9 per node).
cell_counter = {}
xs_all = np.empty(len(assign))
ys_all = np.empty(len(assign))
for i, node in enumerate(assign):
    j = cell_counter.get(node, 0)
    cell_counter[node] = j + 1
    xs_all[i] = cols_w[node] + ((j % 3) - 1) * 0.22
    ys_all[i] = rows_w[node] + (((j // 3) % 3) - 1) * 0.22
handles = []
for sp in ["setosa", "versicolor", "virginica"]:
    idx = np.where(species == sp)[0]
    col, marker = style[sp]
    h = ax1.scatter(xs_all[idx], ys_all[idx], c=col, marker=marker, s=22,
                    edgecolors="black", linewidths=0.4, label=sp)
    handles.append(h)
fig.legend(handles, ["setosa", "versicolor", "virginica"],
           loc="center right", bbox_to_anchor=(0.98, 0.5), frameon=True, title="Species")

# Panel 3: component plane (petal length)
ax2 = axes[2]
im2 = ax2.imshow(petal, origin="upper", cmap="viridis")
setup_grid_ax(ax2, "Petal length (w3)")
fig.colorbar(im2, ax=ax2, label="petal length (z-scored)")

check_figure(fig)
plt.savefig("map.png")
