import csv
import numpy as np
import matplotlib.pyplot as plt
from llm_tools import check_figure, grid_imshow, jitter_in_cells

ROWS, COLS = 8, 5

def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))

weights_rows = read_csv("weights.csv")
# weights[node] = (row, col, w1..w4)
W = np.zeros((ROWS, COLS, 4))
for r in weights_rows:
    node, row, col = int(r["node"]), int(r["row"]), int(r["col"])
    assert node == row * COLS + col
    W[row, col] = [float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])]

node_rows = read_csv("nodes.csv")
best = np.zeros(150, dtype=int)
for r in node_rows:
    best[int(r["flower"])] = int(r["node"])

iris_rows = read_csv("iris.csv")
species_list = [r["Species"] for r in iris_rows]
species_order = ["setosa", "versicolor", "virginica"]

# U-matrix: mean distance to direct (up/down/left/right) neighbours.
U = np.zeros((ROWS, COLS))
for r in range(ROWS):
    for c in range(COLS):
        dists = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            rr, cc = r + dr, c + dc
            if 0 <= rr < ROWS and 0 <= cc < COLS:
                dists.append(np.linalg.norm(W[r, c] - W[rr, cc]))
        U[r, c] = np.mean(dists)

petal = W[:, :, 2]  # w3 = petal length

rng = np.random.default_rng(42)
cells = np.column_stack([best % COLS, best // COLS]).astype(float)  # (col, row)
points = jitter_in_cells(cells, rng)

fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
fig.subplots_adjust(left=0.07, right=0.92, bottom=0.28, top=0.88, wspace=0.35)

# Panel 1: U-matrix
im1 = grid_imshow(axes[0], U, origin="upper", cmap="viridis")
axes[0].set_title("U-matrix")
axes[0].set_xlabel("column")
axes[0].set_ylabel("row")
fig.colorbar(im1, ax=axes[0], label="mean neighbour distance")

# Panel 2: flowers on map
axes[1].set_xlim(-0.5, COLS - 0.5)
axes[1].set_ylim(ROWS - 0.5, -0.5)  # row 0 at top, matching imshow origin="upper"
axes[1].set_xticks(range(COLS))
axes[1].set_yticks(range(ROWS))
axes[1].set_xlabel("column")
axes[1].set_ylabel("row")
axes[1].set_title("Flowers on the map")
colors = {"setosa": "tab:blue", "versicolor": "tab:orange", "virginica": "tab:green"}
markers = {"setosa": "o", "versicolor": "s", "virginica": "^"}
for sp in species_order:
    mask = np.array([s == sp for s in species_list])
    axes[1].scatter(points[mask, 0], points[mask, 1],
                    color=colors[sp], marker=markers[sp], s=36, label=sp)
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=True)
# Draw grid lines to show cells.
for c in range(COLS + 1):
    axes[1].axvline(c - 0.5, color="grey", linewidth=0.5)
for r in range(ROWS + 1):
    axes[1].axhline(r - 0.5, color="grey", linewidth=0.5)

# Panel 3: petal-length component plane
im3 = grid_imshow(axes[2], petal, origin="upper", cmap="viridis")
axes[2].set_title("Petal length (w3)")
axes[2].set_xlabel("column")
axes[2].set_ylabel("row")
fig.colorbar(im3, ax=axes[2], label="petal length weight")

fig.suptitle("Self-organizing map: iris (8 x 5)")
problems = check_figure(fig)
if problems:
    print("check_figure problems:", problems)
plt.savefig("map.png", dpi=120)  # 1320 x 504 px
print("wrote map.png")
