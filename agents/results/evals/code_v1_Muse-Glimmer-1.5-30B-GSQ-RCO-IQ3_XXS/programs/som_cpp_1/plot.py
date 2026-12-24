import csv
import math
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
from llm_tools import check_figure

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

weights_rows = read_csv("weights.csv")
node_rows = read_csv("nodes.csv")
iris_rows = read_csv("iris.csv")

# weights[k][d], node k -> (row, col)
weights = [[float(r[f"w{d}"]) for d in range(1, 5)] for r in weights_rows]
rows = [int(r["row"]) for r in weights_rows]
cols = [int(r["col"]) for r in weights_rows]
assert len(weights) == 40

# U-matrix: mean Euclidean distance (all 4 weights) to up/down/left/right neighbours
u_matrix = [[0.0] * 5 for _ in range(8)]
for k in range(40):
    r, c = rows[k], cols[k]
    neighbours = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < 8 and 0 <= nc < 5:
            neighbours.append(nr * 5 + nc)
    total = 0.0
    for nb in neighbours:
        total += math.sqrt(sum((weights[k][d] - weights[nb][d]) ** 2 for d in range(4)))
    u_matrix[r][c] = total / len(neighbours)

# Component plane: petal length = w3
petal = [[weights[r * 5 + c][2] for c in range(5)] for r in range(8)]

# Best node per flower
best_node = [int(r["node"]) for r in node_rows]

species_order = []
for r in iris_rows:
    if r["Species"] not in species_order:
        species_order.append(r["Species"])
style = {
    "setosa": ("blue", "o"),
    "versicolor": ("orange", "^"),
    "virginica": ("green", "s"),
}
# Fallback for any unexpected species name
for i, sp in enumerate(species_order):
    if sp not in style:
        style[sp] = (["blue", "orange", "green", "red"][i % 4], ["o", "^", "s", "D"][i % 4])

fig = plt.figure(figsize=(12, 4.5))
fig.subplots_adjust(right=0.86)
gs = GridSpec(1, 3, width_ratios=[1, 1, 1], wspace=0.4)
ax_u = fig.add_subplot(gs[0])
ax_sc = fig.add_subplot(gs[1])
ax_c = fig.add_subplot(gs[2])

def set_grid_axes(ax, title):
    ax.set_title(title)
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_xticks(range(5))
    ax.set_yticks(range(8))
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(7.5, -0.5)  # row 0 at the top

# U-matrix
im_u = ax_u.imshow(u_matrix, origin="upper", extent=(-0.5, 4.5, 7.5, -0.5),
                   aspect="auto", cmap="viridis")
set_grid_axes(ax_u, "U-matrix")
fig.colorbar(im_u, ax=ax_u, label="Mean distance")

# Flowers on the map, jittered deterministically within each cell
by_node = {}
for i, node in enumerate(best_node):
    by_node.setdefault(node, []).append(i)
for node, flowers in by_node.items():
    n = len(flowers)
    side = math.ceil(math.sqrt(n))
    for idx, flower in enumerate(flowers):
        gi, gj = divmod(idx, side)
        # Spread over a sub-grid spanning -0.30..+0.30 of the cell
        if side == 1:
            dx, dy = 0.0, 0.0
        else:
            dx = -0.30 + 0.60 * (gj / (side - 1))
            dy = -0.30 + 0.60 * (gi / (side - 1))
        color, marker = style[iris_rows[flower]["Species"]]
        ax_sc.scatter(cols[node] + dx, rows[node] + dy,
                      color=color, marker=marker, s=45, linewidths=0.7,
                      edgecolors="white", zorder=3)
set_grid_axes(ax_sc, "Flowers on the map")
# Grid lines to show cells
for ax in (ax_sc,):
    ax.set_xticks(range(5), minor=False)
    ax.grid(True, color="grey", linewidth=0.4, linestyle="--", alpha=0.5)
    ax.set_xticks([x - 0.5 for x in range(1, 5)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, 8)], minor=True)
    ax.grid(which="minor", color="grey", linewidth=0.4, linestyle="--", alpha=0.5)

handles = [
    Line2D([], [], color=style[sp][0], marker=style[sp][1], linestyle="None",
           markersize=8, markeredgecolor="white", label=sp)
    for sp in species_order
]
fig.legend(handles=handles, title="Species", loc="center right",
           bbox_to_anchor=(0.99, 0.5), frameon=False)

# Component plane: petal length
im_c = ax_c.imshow(petal, origin="upper", extent=(-0.5, 4.5, 7.5, -0.5),
                   aspect="auto", cmap="viridis")
set_grid_axes(ax_c, "Component plane: petal length")
fig.colorbar(im_c, ax=ax_c, label="Petal length (z-scored weight)")

check_figure(fig)
fig.savefig("map.png", dpi=100)
