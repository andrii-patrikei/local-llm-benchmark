import csv
import numpy as np
import matplotlib.pyplot as plt
from llm_tools import check_figure

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

wrows = sorted(read_csv("weights.csv"), key=lambda r: int(r["node"]))
nrows = sorted(read_csv("nodes.csv"), key=lambda r: int(r["flower"]))
iris = read_csv("iris.csv")

W = np.array([[float(r[k]) for k in ("w1", "w2", "w3", "w4")] for r in wrows])
rows = np.array([int(r["row"]) for r in wrows])
cols = np.array([int(r["col"]) for r in wrows])
node_of = np.array([int(r["node"]) for r in nrows])
species = [r["Species"] for r in iris]
n_rows, n_cols = 8, 5

def grid_from_nodes(values):
    g = np.full((n_rows, n_cols), np.nan)
    for k in range(40):
        g[rows[k], cols[k]] = values[k]
    return g

# U-matrix: mean 4-D distance to direct neighbours (up/down/left/right)
u_vals = np.full(40, np.nan)
for k in range(40):
    r, c = int(rows[k]), int(cols[k])
    dists = []
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        rr, cc = r + dr, c + dc
        if 0 <= rr < n_rows and 0 <= cc < n_cols:
            dists.append(np.linalg.norm(W[k] - W[rr * n_cols + cc]))
    u_vals[k] = np.mean(dists)
u_grid = grid_from_nodes(u_vals)
petal_grid = grid_from_nodes(W[:, 2])

def style_axes(ax):
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)  # row 0 at top, same in all panels
    ax.set_xticks(range(n_cols))
    ax.set_yticks(range(n_rows))
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

fig, axes = plt.subplots(1, 3, figsize=(12, 5.5), gridspec_kw={"wspace": 0.35})
im0 = axes[0].imshow(u_grid, origin="upper")
axes[0].set_title("U-matrix")
style_axes(axes[0])
fig.colorbar(im0, ax=axes[0], label="Mean neighbour distance")

# Deterministic 3x3 sub-grid per node (max 7 flowers per node): no point hides another.
jitter = np.zeros((150, 2))
counts = {}
for i, nd in enumerate(node_of):
    idx = counts.get(nd, 0)
    counts[nd] = idx + 1
    jitter[i] = [((idx % 3) - 1) * 0.22, ((idx // 3) - 1) * 0.22]
species_colors = {"setosa": "#1f77b4", "versicolor": "#ff7f0e", "virginica": "#2ca02c"}
species_markers = {"setosa": "o", "versicolor": "^", "virginica": "s"}
for sp in ["setosa", "versicolor", "virginica"]:
    idx = [i for i, s in enumerate(species) if s == sp]
    xs = cols[node_of[idx]] + jitter[idx, 0]
    ys = rows[node_of[idx]] + jitter[idx, 1]
    axes[1].scatter(xs, ys, c=species_colors[sp], marker=species_markers[sp],
                    s=45, edgecolors="white", linewidths=0.5, label=sp)
axes[1].set_title("Flowers on the map")
style_axes(axes[1])
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), title="Species", ncols=3)

im2 = axes[2].imshow(petal_grid, origin="upper")
axes[2].set_title("Petal length (w3)")
style_axes(axes[2])
fig.colorbar(im2, ax=axes[2], label="Petal length (z-scored weight)")

fig.subplots_adjust(bottom=0.28)
check_figure(fig)
fig.savefig("map.png", dpi=100, bbox_inches="tight")
print("map.png written")
