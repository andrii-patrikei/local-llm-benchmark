import csv
import math

import matplotlib.pyplot as plt
import numpy as np
from llm_tools import check_figure

# weights.csv: node,row,col,w1,w2,w3,w4
rows = list(csv.DictReader(open("weights.csv")))
W = np.zeros((8, 5, 4))
for r in rows:
    node = int(r["node"]); row = int(r["row"]); col = int(r["col"])
    W[row, col] = [float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])]

# U-matrix: mean Euclidean distance to up/down/left/right neighbours.
U = np.zeros((8, 5))
for row in range(8):
    for col in range(5):
        dists = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = row + dr, col + dc
            if 0 <= nr < 8 and 0 <= nc < 5:
                dists.append(np.linalg.norm(W[row, col] - W[nr, nc]))
        U[row, col] = float(np.mean(dists)) if dists else 0.0

# nodes.csv + iris.csv
node_of = {}
for r in csv.DictReader(open("nodes.csv")):
    node_of[int(r["flower"])] = int(r["node"])
iris = list(csv.DictReader(open("iris.csv")))
species = [r["Species"] for r in iris]

# Deterministic jitter: grid layout inside each cell, by rank within node.
from collections import defaultdict
by_node = defaultdict(list)
for flower in range(150):
    by_node[node_of[flower]].append(flower)
pos = {}
for node, flowers in by_node.items():
    n = len(flowers)
    grid = int(math.ceil(math.sqrt(n))) if n else 1
    # offsets centred in cell, within +/-0.35
    if grid == 1:
        offsets = [(0.0, 0.0)]
    else:
        step = 0.7 / grid
        offsets = []
        for idx in range(n):
            gx = idx % grid
            gy = idx // grid
            dx = (gx - (grid - 1) / 2.0) * step
            dy = (gy - (grid - 1) / 2.0) * step
            offsets.append((dx, dy))
    for flower, (dx, dy) in zip(flowers, offsets):
        pos[flower] = (node % 5 + dx, node // 5 + dy)

style = {
    "setosa": ("o", "#1f77b4"),
    "versicolor": ("s", "#ff7f0e"),
    "virginica": ("^", "#2ca02c"),
}
# order species by first appearance for legend consistency
order_species = []
for s in species:
    if s not in order_species:
        order_species.append(s)

fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
fig.suptitle("Self-organizing map of iris flowers (8 x 5)")

ax = axes[0]
im = ax.imshow(U, origin="upper", aspect="equal")
ax.set_title("U-matrix")
ax.set_xlabel("Column"); ax.set_ylabel("Row")
ax.set_xticks(range(5)); ax.set_yticks(range(8))
ax.set_xlim(-0.5, 4.5); ax.set_ylim(7.5, -0.5)
fig.colorbar(im, ax=ax, label="Mean distance to neighbours")

ax = axes[1]
for s in order_species:
    marker, color = style[s]
    xs = [pos[f][0] for f in range(150) if species[f] == s]
    ys = [pos[f][1] for f in range(150) if species[f] == s]
    ax.scatter(xs, ys, marker=marker, color=color, s=45, edgecolors="black", linewidths=0.4, label=s)
ax.set_title("Flowers on the map")
ax.set_xlabel("Column"); ax.set_ylabel("Row")
ax.set_xticks(range(5)); ax.set_yticks(range(8))
ax.set_xlim(-0.5, 4.5); ax.set_ylim(7.5, -0.5)
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), title="Species")

ax = axes[2]
im2 = ax.imshow(W[:, :, 2], origin="upper", aspect="equal")
ax.set_title("Petal length (component plane)")
ax.set_xlabel("Column"); ax.set_ylabel("Row")
ax.set_xticks(range(5)); ax.set_yticks(range(8))
ax.set_xlim(-0.5, 4.5); ax.set_ylim(7.5, -0.5)
fig.colorbar(im2, ax=ax, label="Petal length (z-scored)")

fig.tight_layout(rect=[0, 0, 0.88, 0.94])
check_figure(fig)
fig.savefig("map.png", dpi=100)
