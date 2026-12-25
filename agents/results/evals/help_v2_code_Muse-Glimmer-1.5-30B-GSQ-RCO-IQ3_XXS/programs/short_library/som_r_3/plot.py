import csv
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure

def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

weights = load("weights.csv")
nodes = load("nodes.csv")
iris = load("iris.csv")

# Weights arranged by (row, col): 8 rows x 5 columns, node k -> row k//5, col k%5.
W = [[None] * 5 for _ in range(8)]
for r in weights:
    W[int(r["row"])][int(r["col"])] = [float(r["w1"]), float(r["w2"]),
                                        float(r["w3"]), float(r["w4"])]

# U-matrix: mean Euclidean distance (all 4 weights) to direct neighbours
# (up, down, left, right).
U = [[0.0] * 5 for _ in range(8)]
for i in range(8):
    for j in range(5):
        dists = []
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < 8 and 0 <= nj < 5:
                dists.append(math.sqrt(sum((W[i][j][d] - W[ni][nj][d]) ** 2
                                           for d in range(4))))
        U[i][j] = sum(dists) / len(dists)

# Petal-length component plane (w3).
petal = [[W[i][j][2] for j in range(5)] for i in range(8)]

species_style = {
    "setosa":     ("blue",  "o"),
    "versicolor": ("orange", "^"),
    "virginica":  ("green",  "s"),
}

fig, axes = plt.subplots(1, 3, figsize=(12, 5.5),
                         gridspec_kw={"width_ratios": [1.0, 1.3, 1.0]})
fig.subplots_adjust(top=0.88, bottom=0.28, wspace=0.35)

# 1) U-matrix
ax = axes[0]
im = ax.imshow(U, origin="upper", aspect="equal", cmap="viridis")
ax.set_title("U-matrix")
ax.set_xlabel("Column"); ax.set_ylabel("Row")
ax.set_xticks(range(5)); ax.set_yticks(range(8))
ax.set_xlim(-0.5, 4.5); ax.set_ylim(7.5, -0.5)
fig.colorbar(im, ax=ax, label="Mean neighbour distance")

# 2) Flowers on the map, jittered deterministically within each cell.
ax = axes[1]
ax.set_title("Flowers on the map")
ax.set_xlabel("Column"); ax.set_ylabel("Row")
ax.set_xticks(range(5)); ax.set_yticks(range(8))
ax.set_xlim(-0.5, 4.5); ax.set_ylim(7.5, -0.5)
ax.grid(True, color="gray", linewidth=0.5, alpha=0.5)
# Deterministic sub-grid offsets: up to 9 flowers per cell (max is 7 here).
counts = {}
for idx, row in enumerate(nodes):
    node = int(row["node"])
    m = counts.get(node, 0)
    counts[node] = m + 1
    r, c = node // 5, node % 5
    dx = ((m % 3) - 1) * 0.22
    dy = ((m // 3) - 1) * 0.22
    color, marker = species_style[iris[idx]["Species"]]
    ax.scatter([c + dx], [r + dy], color=color, marker=marker, s=45,
               edgecolors="black", linewidth=0.4, zorder=3)
# Legend outside the data area, below the panel.
handles = [plt.Line2D([], [], color=c, marker=m, markersize=8,
                      markeredgecolor="black", label=s)
           for s, (c, m) in species_style.items()]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18),
          title="Species", frameon=True)

# 3) Component plane: petal length (w3)
ax = axes[2]
im = ax.imshow(petal, origin="upper", aspect="equal", cmap="viridis")
ax.set_title("Component plane: petal length")
ax.set_xlabel("Column"); ax.set_ylabel("Row")
ax.set_xticks(range(5)); ax.set_yticks(range(8))
ax.set_xlim(-0.5, 4.5); ax.set_ylim(7.5, -0.5)
fig.colorbar(im, ax=ax, label="Petal length weight")

check_figure(fig)
fig.savefig("map.png", dpi=100)
print("wrote map.png")
