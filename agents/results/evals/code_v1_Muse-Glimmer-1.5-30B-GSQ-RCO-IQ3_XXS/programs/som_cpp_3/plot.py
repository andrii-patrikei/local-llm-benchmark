import csv
import math
import matplotlib.pyplot as plt
import numpy as np

# Load weights
weights = np.zeros((40, 4))
rows = []
cols = []
with open("weights.csv") as f:
    r = csv.DictReader(f)
    for row in r:
        k = int(row["node"])
        rows.append(int(row["row"]))
        cols.append(int(row["col"]))
        weights[k] = [float(row["w1"]), float(row["w2"]), float(row["w3"]), float(row["w4"])]

# Grid 8 rows x 5 cols
W = np.zeros((8, 5, 4))
for k in range(40):
    W[rows[k], cols[k]] = weights[k]

# U-matrix
U = np.zeros((8, 5))
for r in range(8):
    for c in range(5):
        dists = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 8 and 0 <= nc < 5:
                dists.append(np.linalg.norm(W[r, c] - W[nr, nc]))
        U[r, c] = float(np.mean(dists)) if dists else 0.0

# Load nodes and iris
assign = {}
with open("nodes.csv") as f:
    r = csv.DictReader(f)
    for row in r:
        assign[int(row["flower"])] = int(row["node"])

species_list = []
with open("iris.csv") as f:
    r = csv.DictReader(f)
    for row in r:
        species_list.append(row["Species"])

species_info = {
    "setosa": ("o", "tab:green"),
    "versicolor": ("^", "tab:orange"),
    "virginica": ("s", "tab:blue"),
}
# Fallback for any unexpected species
for i, sp in enumerate(set(species_list)):
    if sp not in species_info:
        species_info[sp] = ("D", f"C{i}")

fig, axes = plt.subplots(1, 3, figsize=(12, 5), dpi=100)
fig.subplots_adjust(left=0.06, right=0.97, top=0.88, bottom=0.22, wspace=0.35)

def setup_ax(ax, title):
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(7.5, -0.5)  # row 0 at top, same orientation everywhere
    ax.set_xticks(range(5))
    ax.set_yticks(range(8))

# Panel 1: U-matrix
ax = axes[0]
setup_ax(ax, "U-matrix")
im1 = ax.imshow(U, origin="upper", cmap="viridis")
# Grid lines between cells
for c in range(6):
    ax.axvline(c - 0.5, color="white", linewidth=0.5)
for r in range(9):
    ax.axhline(r - 0.5, color="white", linewidth=0.5)
fig.colorbar(im1, ax=ax, label="Mean neighbour distance")

# Panel 2: flowers
ax = axes[1]
setup_ax(ax, "Flowers on map")
# Deterministic jitter: flowers sharing a node occupy a 3x3 sub-grid
# within the cell, so no two points coincide.
jitter = {}
seen = {}
for flower in range(150):
    k = assign[flower]
    idx = seen.get(k, 0)
    seen[k] = idx + 1
    jitter[flower] = (((idx % 3) - 1) * 0.25, (((idx // 3) % 3) - 1) * 0.25)
for sp in sorted(set(species_list)):
    marker, color = species_info[sp]
    xs, ys = [], []
    for flower in range(150):
        if species_list[flower] != sp:
            continue
        k = assign[flower]
        r, c = rows[k], cols[k]
        dx, dy = jitter[flower]
        xs.append(c + dx)
        ys.append(r + dy)
    ax.scatter(xs, ys, marker=marker, color=color, s=35, edgecolors="black", linewidths=0.4, label=sp, zorder=3)
# Cell boundaries
for c in range(6):
    ax.axvline(c - 0.5, color="gray", linewidth=0.5)
for r in range(9):
    ax.axhline(r - 0.5, color="gray", linewidth=0.5)
# Legend outside the data (below the panel)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=10, frameon=True)

# Panel 3: petal length component plane (w3)
ax = axes[2]
setup_ax(ax, "Petal length (w3)")
comp = W[:, :, 2]
im3 = ax.imshow(comp, origin="upper", cmap="viridis")
for c in range(6):
    ax.axvline(c - 0.5, color="white", linewidth=0.5)
for r in range(9):
    ax.axhline(r - 0.5, color="white", linewidth=0.5)
fig.colorbar(im3, ax=ax, label="Petal length (z-scored)")

from llm_tools import check_figure
check_figure(fig)
fig.savefig("map.png")
plt.close(fig)
