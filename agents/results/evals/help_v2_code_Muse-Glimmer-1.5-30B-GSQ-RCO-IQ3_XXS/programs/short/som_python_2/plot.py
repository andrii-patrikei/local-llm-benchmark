import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure

ROWS = 8
COLS = 5

# load weights
weights = np.zeros((ROWS, COLS, 4))
with open("weights.csv", newline="") as f:
    for r in csv.DictReader(f):
        weights[int(r["row"]), int(r["col"])] = [
            float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])]

# load nodes
best = {}
with open("nodes.csv", newline="") as f:
    for r in csv.DictReader(f):
        best[int(r["flower"])] = int(r["node"])

# load species
species = []
with open("iris.csv", newline="") as f:
    for r in csv.DictReader(f):
        species.append(r["Species"])

# ---- U-matrix ----
u = np.zeros((ROWS, COLS))
for r in range(ROWS):
    for c in range(COLS):
        neigh = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                neigh.append(np.linalg.norm(weights[r, c] - weights[nr, nc]))
        u[r, c] = np.mean(neigh) if neigh else 0.0

# ---- petal length plane (w3) ----
petal = weights[:, :, 2]

fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), dpi=100)
ax_u, ax_sc, ax_p = axes

# U-matrix
im_u = ax_u.imshow(u, origin="upper", interpolation="nearest",
                   extent=(-0.5, COLS - 0.5, ROWS - 0.5, -0.5))
ax_u.set_title("U-matrix")
fig.colorbar(im_u, ax=ax_u, label="Mean neighbour distance")

# Scatter: flowers at nodes, spread on a small deterministic grid within the cell
# so no two flowers at the same node coincide.
per_node_count = {}
offsets = {}
for i in range(150):
    k = best[i]
    idx = per_node_count.get(k, 0)
    per_node_count[k] = idx + 1
    offsets[i] = ((idx % 4 - 1.5) * 0.18, (idx // 4 - 1.5) * 0.18)
styles = {
    "setosa":    {"color": "#1f77b4", "marker": "o",  "label": "setosa"},
    "versicolor": {"color": "#ff7f0e", "marker": "^", "label": "versicolor"},
    "virginica": {"color": "#2ca02c", "marker": "s",  "label": "virginica"},
}
for sp in sorted(styles):
    xs, ys = [], []
    for i in range(150):
        if species[i] != sp:
            continue
        k = best[i]
        dx, dy = offsets[i]
        xs.append((k % COLS) + dx)
        ys.append((k // COLS) + dy)
    ax_sc.scatter(xs, ys, color=styles[sp]["color"], marker=styles[sp]["marker"],
                  edgecolors="black", linewidths=0.4, s=28, label=styles[sp]["label"])
ax_sc.set_title("Flowers on the map")
ax_sc.set_xlim(-0.5, COLS - 0.5)
ax_sc.set_ylim(ROWS - 0.5, -0.5)  # row 0 at top, same as imshow
ax_sc.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=True)

# Component plane: petal length
im_p = ax_p.imshow(petal, origin="upper", interpolation="nearest",
                   extent=(-0.5, COLS - 0.5, ROWS - 0.5, -0.5))
ax_p.set_title("Petal length")
fig.colorbar(im_p, ax=ax_p, label="Petal length (z-scored weight)")

for ax in axes:
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    ax.set_xlim(-0.5, COLS - 0.5)
    # for imshow axes, ylim already set by extent; enforce row 0 top
    ax.set_ylim(ROWS - 0.5, -0.5)

fig.tight_layout()
check_figure(fig)
fig.savefig("map.png", dpi=100)
print("wrote map.png")
