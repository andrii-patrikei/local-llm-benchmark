import csv
import numpy as np
import matplotlib.pyplot as plt
from llm_tools import check_figure

def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))

weights = read_csv("weights.csv")
nodes = read_csv("nodes.csv")
iris = read_csv("iris.csv")

NROWS, NCOLS = 8, 5
W = np.zeros((NROWS, NCOLS, 4))
for r in weights:
    W[int(r["row"]), int(r["col"])] = [float(r["w1"]), float(r["w2"]),
                                       float(r["w3"]), float(r["w4"])]

# U-matrix: mean Euclidean distance (all 4 weights) to up/down/left/right neighbours.
U = np.zeros((NROWS, NCOLS))
for i in range(NROWS):
    for j in range(NCOLS):
        dists = []
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < NROWS and 0 <= nj < NCOLS:
                dists.append(np.linalg.norm(W[i, j] - W[ni, nj]))
        U[i, j] = np.mean(dists)

petal = W[:, :, 2]  # w3 = Petal.Length

fig, axes = plt.subplots(1, 3, figsize=(11, 5.5), sharex=True, sharey=True)
fig.subplots_adjust(left=0.06, right=0.95, top=0.88, bottom=0.22, wspace=0.35)

def setup_ax(ax, title):
    ax.set_title(title)
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_xticks(range(NCOLS))
    ax.set_yticks(range(NROWS))
    ax.set_xlim(-0.5, NCOLS - 0.5)
    ax.set_ylim(NROWS - 0.5, -0.5)  # row 0 at top, same in all panels

im0 = axes[0].imshow(U, origin="upper", interpolation="nearest", cmap="viridis")
setup_ax(axes[0], "U-matrix")
fig.colorbar(im0, ax=axes[0], label="mean neighbour distance")

# Flowers on the map: deterministic 3x3 sub-grid offsets per node,
# so flowers sharing a node never coincide (max 9 flowers per node).
styles = {
    "setosa": ("#1f77b4", "o"),
    "versicolor": ("#ff7f0e", "^"),
    "virginica": ("#2ca02c", "s"),
}
node_lookup = {int(r["flower"]): int(r["node"]) for r in nodes}
slot = {}
for species, (color, marker) in styles.items():
    xs, ys = [], []
    for f, row in enumerate(iris):
        if row["Species"] != species:
            continue
        k = node_lookup[f]
        m = slot.get(k, 0)
        slot[k] = m + 1
        offs = [-0.28, 0.0, 0.28]
        dx, dy = offs[m % 3], offs[(m // 3) % 3]
        xs.append((k % NCOLS) + dx)
        ys.append((k // NCOLS) + dy)
    axes[1].scatter(xs, ys, c=color, marker=marker, s=55, edgecolors="black",
                    linewidths=0.4, label=species)
setup_ax(axes[1], "Flowers on the map")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                ncol=3, title="Species", frameon=True)

im2 = axes[2].imshow(petal, origin="upper", interpolation="nearest", cmap="viridis")
setup_ax(axes[2], "Component plane: petal length")
fig.colorbar(im2, ax=axes[2], label="z-scored petal length")

check_figure(fig)
fig.savefig("map.png", dpi=100)
