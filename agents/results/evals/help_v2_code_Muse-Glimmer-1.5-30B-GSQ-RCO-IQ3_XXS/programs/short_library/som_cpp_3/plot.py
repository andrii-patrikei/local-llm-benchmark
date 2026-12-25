import csv
import numpy as np
import matplotlib.pyplot as plt
from llm_tools import check_figure

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

weights_rows = read_csv("weights.csv")
nodes_rows = read_csv("nodes.csv")
iris_rows = read_csv("iris.csv")

# Weight matrix: rows 0..7, cols 0..4, 4 features.
W = np.zeros((8, 5, 4))
for r in weights_rows:
    row = int(r["row"]); col = int(r["col"])
    W[row, col] = [float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])]

# U-matrix: mean distance to up/down/left/right neighbours.
U = np.zeros((8, 5))
for i in range(8):
    for j in range(5):
        dists = []
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < 8 and 0 <= nj < 5:
                dists.append(np.linalg.norm(W[i, j] - W[ni, nj]))
        U[i, j] = np.mean(dists) if dists else 0.0

species_list = []
for r in iris_rows:
    s = r["Species"].strip('"')
    if s not in species_list:
        species_list.append(s)

# Deterministic offsets within each cell, arranged on a small grid
# per node so no flower hides another.
positions = {}
by_node = {}
for idx, r in enumerate(nodes_rows):
    by_node.setdefault(int(r["node"]), []).append(idx)
for node, idxs in by_node.items():
    m = len(idxs)
    n_cols = int(np.ceil(np.sqrt(m)))
    n_rows = int(np.ceil(m / n_cols))
    for pos, idx in enumerate(idxs):
        gx = pos % n_cols; gy = pos // n_cols
        ox = -0.35 + (0.7 * gx / max(n_cols - 1, 1) if n_cols > 1 else 0.0)
        oy = -0.35 + (0.7 * gy / max(n_rows - 1, 1) if n_rows > 1 else 0.0)
        positions[idx] = (ox, oy)
jitter = np.array([positions[i] for i in range(150)])

styles = {
    "setosa": ("o", "#1f77b4"),
    "versicolor": ("s", "#ff7f0e"),
    "virginica": ("^", "#2ca02c"),
}
# Fallback for any unexpected species.
fallback = [("D", "#9467bd"), ("x", "#d62728"), ("*", "#8c5642")]
for idx, s in enumerate(species_list):
    if s not in styles:
        styles[s] = fallback[idx % len(fallback)]

fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
fig.suptitle("Self-organizing map (8 x 5) on iris", fontsize=13)

# Panel 1: U-matrix.
ax = axes[0]
im = ax.imshow(U, origin="upper", cmap="viridis")
ax.set_xticks(np.arange(5)); ax.set_xticklabels(np.arange(5))
ax.set_yticks(np.arange(8)); ax.set_yticklabels(np.arange(8))
ax.set_xlabel("column"); ax.set_ylabel("row")
ax.set_title("U-matrix")
fig.colorbar(im, ax=ax, label="mean neighbour distance")

# Panel 2: flowers at their best node.
ax = axes[1]
for s in species_list:
    xs, ys = [], []
    for idx, r in enumerate(iris_rows):
        if r["Species"].strip('"') != s:
            continue
        node = int(nodes_rows[idx]["node"])
        xs.append((node % 5) + jitter[idx, 0])
        ys.append((node // 5) + jitter[idx, 1])
    marker, color = styles[s]
    ax.scatter(xs, ys, marker=marker, color=color, s=55, edgecolors="black", linewidths=0.4, label=s)
ax.set_xlim(-0.6, 4.6); ax.set_ylim(7.6, -0.6)  # row 0 at top
ax.set_xticks(np.arange(5)); ax.set_xticklabels(np.arange(5))
ax.set_yticks(np.arange(8)); ax.set_yticklabels(np.arange(8))
ax.set_xlabel("column"); ax.set_ylabel("row")
ax.set_title("Flowers at best node")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), title="Species")

# Panel 3: component plane, petal length (w3).
ax = axes[2]
im = ax.imshow(W[:, :, 2], origin="upper", cmap="viridis")
ax.set_xticks(np.arange(5)); ax.set_xticklabels(np.arange(5))
ax.set_yticks(np.arange(8)); ax.set_yticklabels(np.arange(8))
ax.set_xlabel("column"); ax.set_ylabel("row")
ax.set_title("Component plane: Petal.Length (w3)")
fig.colorbar(im, ax=ax, label="z-scored petal length")

fig.tight_layout(rect=[0, 0, 0.92, 0.93])
check_figure(fig)
fig.savefig("map.png", dpi=100)
plt.close(fig)
