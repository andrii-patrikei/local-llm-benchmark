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

# Weights as arrays indexed by node 0..39, columns w1..w4
node_order = sorted(weights_rows, key=lambda r: int(r["node"]))
Wmat = np.array([[float(r[c]) for c in ("w1", "w2", "w3", "w4")] for r in node_order])

def grid_of(col_idx):
    return np.array([float(r["w%d" % (col_idx + 1)]) for r in node_order]).reshape(8, 5)

# U-matrix: mean Euclidean distance (all 4 weights) to direct neighbours
umatrix = np.full((8, 5), np.nan)
for r in range(8):
    for c in range(5):
        dists = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 8 and 0 <= nc < 5:
                dists.append(np.linalg.norm(Wmat[r * 5 + c] - Wmat[nr * 5 + nc]))
        umatrix[r, c] = np.mean(dists)

fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), dpi=100)
fig.suptitle("Self-organizing map: Iris (8 x 5)", fontsize=13)

def set_grid_axes(ax):
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(7.5, -0.5)  # row 0 at top
    ax.set_xticks(range(5))
    ax.set_yticks(range(8))
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.grid(True, color="white", linewidth=0.5)

im1 = axes[0].imshow(umatrix)
axes[0].set_title("U-matrix")
set_grid_axes(axes[0])
fig.colorbar(im1, ax=axes[0], label="Mean neighbour distance")

# Flowers at their nodes, spread on a 3x3 sub-grid within each cell
# (one distinct offset per flower sharing a node), so none hides another.
node_by_flower = {int(r["flower"]): int(r["node"]) for r in nodes_rows}
counts = {}
offsets = {}
for i in range(len(iris_rows)):
    k = node_by_flower[i]
    c = counts.get(k, 0)
    counts[k] = c + 1
    offsets[i] = (((c % 3) - 1) * 0.22, ((c // 3) % 3 - 1) * 0.22)
style = {
    "setosa": ("blue", "o"),
    "versicolor": ("orange", "^"),
    "virginica": ("green", "s"),
}
for species, (color, marker) in style.items():
    idx = [i for i, r in enumerate(iris_rows) if r["Species"] == species]
    xs = [node_by_flower[i] % 5 + offsets[i][0] for i in idx]
    ys = [node_by_flower[i] // 5 + offsets[i][1] for i in idx]
    axes[1].scatter(xs, ys, c=color, marker=marker, s=28, edgecolors="black",
                    linewidths=0.4, label=species)
axes[1].set_title("Flowers on the map")
set_grid_axes(axes[1])
axes[1].legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), title="Species")

im3 = axes[2].imshow(grid_of(2))  # w3 = petal length
axes[2].set_title("Petal length (w3)")
set_grid_axes(axes[2])
fig.colorbar(im3, ax=axes[2], label="Petal length weight")

plt.tight_layout(rect=[0, 0, 0.92, 0.94])
check_figure(fig)
fig.savefig("map.png")
print("wrote map.png")
