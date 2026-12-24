import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure

# Read weights.csv
weights = np.zeros((40, 4))
with open("weights.csv") as f:
    r = csv.DictReader(f)
    for row in r:
        k = int(row["node"])
        weights[k] = [float(row["w1"]), float(row["w2"]), float(row["w3"]), float(row["w4"])]

# Read nodes.csv
node_of = {}
with open("nodes.csv") as f:
    r = csv.DictReader(f)
    for row in r:
        node_of[int(row["flower"])] = int(row["node"])

# Read iris.csv
species = []
with open("iris.csv") as f:
    r = csv.DictReader(f)
    for row in r:
        species.append(row["Species"])

ROWS, COLS = 8, 5
# Grid arrays indexed [row, col]
W = weights.reshape(ROWS, COLS, 4)

# U-matrix: mean distance to direct neighbours (up, down, left, right)
U = np.zeros((ROWS, COLS))
for r in range(ROWS):
    for c in range(COLS):
        dists = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                dists.append(np.linalg.norm(W[r, c] - W[nr, nc]))
        U[r, c] = np.mean(dists) if dists else 0.0

# Component plane: petal length = w3
comp = W[:, :, 2]

Xedges = np.arange(COLS + 1)
Yedges = np.arange(ROWS + 1)

fig, axes = plt.subplots(1, 3, figsize=(12, 6), sharex=True, sharey=True)

# Panel 1: U-matrix
im0 = axes[0].pcolormesh(Xedges, Yedges, U, shading="flat", cmap="viridis")
axes[0].set_title("U-matrix")
cb0 = fig.colorbar(im0, ax=axes[0])
cb0.set_label("Mean distance to neighbours")

# Panel 2: flowers on map
ax = axes[1]
ax.set_title("Flowers on the map")
# Group by node for deterministic spreading
from collections import defaultdict
groups = defaultdict(list)
for flower in range(len(species)):
    groups[node_of[flower]].append(flower)

style = {
    "setosa": ("blue", "o"),
    "versicolor": ("orange", "^"),
    "virginica": ("green", "D"),
}
# Fallback by order of appearance
palette = [("blue", "o"), ("orange", "^"), ("green", "D"), ("red", "s"), ("purple", "v")]
uniq_species = []
for s in species:
    if s not in uniq_species:
        uniq_species.append(s)
for idx, sp in enumerate(uniq_species):
    key = sp.lower()
    if key in style:
        color, marker = style[key]
    else:
        color, marker = palette[idx % len(palette)]
    xs, ys = [], []
    for flower in range(len(species)):
        if species[flower] != sp:
            continue
        node = node_of[flower]
        r, c = node // COLS, node % COLS
        pos_in_group = groups[node].index(flower)
        # Deterministic grid spread within cell
        dx = ((pos_in_group % 4) - 1.5) * 0.16
        dy = (((pos_in_group // 4) % 4) - 1.5) * 0.16
        xs.append(c + 0.5 + dx)
        ys.append(r + 0.5 + dy)
    ax.scatter(xs, ys, color=color, marker=marker, s=45, edgecolors="black", linewidths=0.4, label=sp, zorder=3)
leg = ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), title="Species")
leg.set_zorder(10)

# Panel 3: component plane
im2 = axes[2].pcolormesh(Xedges, Yedges, comp, shading="flat", cmap="viridis")
axes[2].set_title("Petal length")
cb2 = fig.colorbar(im2, ax=axes[2])
cb2.set_label("Petal length weight")

for ax in axes:
    ax.set_xlim(0, COLS)
    ax.set_ylim(0, ROWS)
    ax.set_xticks(np.arange(COLS) + 0.5)
    ax.set_xticklabels([str(c) for c in range(COLS)])
    ax.set_yticks(np.arange(ROWS) + 0.5)
    ax.set_yticklabels([str(r) for r in range(ROWS)])
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.invert_yaxis()
    ax.set_aspect("equal")

fig.tight_layout()
check_figure(fig)
fig.savefig("map.png", dpi=100)
