import csv
import math
import matplotlib.pyplot as plt
import numpy as np

from llm_tools import check_figure

ROWS, COLS = 8, 5

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

weights_rows = read_csv("weights.csv")
# weights[node] = (row, col, [w1..w4])
w = np.zeros((ROWS, COLS, 4))
for r in weights_rows:
    node = int(r["node"]); row = int(r["row"]); col = int(r["col"])
    w[row, col] = [float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])]

# U-matrix: mean distance to up/down/left/right neighbours
u = np.zeros((ROWS, COLS))
for row in range(ROWS):
    for col in range(COLS):
        dists = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = row + dr, col + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                dists.append(float(np.linalg.norm(w[row, col] - w[nr, nc])))
        u[row, col] = float(np.mean(dists)) if dists else 0.0

nodes_rows = read_csv("nodes.csv")
best = {}
for r in nodes_rows:
    best[int(r["flower"])] = int(r["node"])

iris_rows = read_csv("iris.csv")
species = [r["Species"] for r in iris_rows]

style = {
    "setosa": {"color": "tab:blue", "marker": "o"},
    "versicolor": {"color": "tab:orange", "marker": "^"},
    "virginica": {"color": "tab:green", "marker": "D"},
}

# Deterministic grid packing within each node's cell (row, col) so no two
# points in the same cell share a position.
from collections import defaultdict
by_node = defaultdict(list)
for flower in range(len(iris_rows)):
    by_node[best[flower]].append(flower)

positions = {}
for node, flowers in by_node.items():
    row, col = divmod(node, COLS)
    n = len(flowers)
    cols_grid = math.ceil(math.sqrt(n))
    rows_grid = math.ceil(n / cols_grid)
    sx = 0.7 / max(cols_grid - 1, 1) if cols_grid > 1 else 0.0
    sy = 0.7 / max(rows_grid - 1, 1) if rows_grid > 1 else 0.0
    for idx, flower in enumerate(flowers):
        gr, gc = divmod(idx, cols_grid)
        x = col + (gc - (cols_grid - 1) / 2.0) * sx
        y = row + (gr - (rows_grid - 1) / 2.0) * sy
        positions[flower] = (x, y)

fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
fig.subplots_adjust(left=0.07, right=0.93, top=0.88, bottom=0.38, wspace=0.35)

def setup_ax(ax, title):
    ax.set_title(title)
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    ax.set_xlim(-0.5, COLS - 0.5)
    ax.set_ylim(ROWS - 0.5, -0.5)  # row 0 at top, same for all panels
    ax.grid(True, color="white", linewidth=0.5)

# Panel 1: U-matrix
setup_ax(axes[0], "U-matrix")
im0 = axes[0].imshow(u, origin="upper", cmap="viridis", aspect="equal")
fig.colorbar(im0, ax=axes[0], label="mean distance to neighbours")

# Panel 2: flowers on map
setup_ax(axes[1], "Flowers on map")
for sp, st in style.items():
    xs = [positions[f][0] for f in range(len(iris_rows)) if species[f] == sp]
    ys = [positions[f][1] for f in range(len(iris_rows)) if species[f] == sp]
    axes[1].scatter(xs, ys, color=st["color"], marker=st["marker"], s=35,
                    edgecolors="black", linewidths=0.4, label=sp)
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, title="Species")

# Panel 3: petal length component plane (w3)
setup_ax(axes[2], "Petal length (w3)")
im2 = axes[2].imshow(w[:, :, 2], origin="upper", cmap="viridis", aspect="equal")
fig.colorbar(im2, ax=axes[2], label="petal length weight")

check_figure(fig)
fig.savefig("map.png", dpi=100)
print("wrote map.png")
