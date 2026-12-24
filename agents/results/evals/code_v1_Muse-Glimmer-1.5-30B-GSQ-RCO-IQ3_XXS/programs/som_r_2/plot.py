import csv
import numpy as np
import matplotlib.pyplot as plt

# Load weights, nodes, iris
weights = []
with open("weights.csv", newline="") as f:
    r = csv.DictReader(f)
    for row in r:
        weights.append((int(row["node"]), int(row["row"]), int(row["col"]),
                        float(row["w1"]), float(row["w2"]), float(row["w3"]), float(row["w4"])))
weights.sort(key=lambda t: t[0])

nodes = []
with open("nodes.csv", newline="") as f:
    r = csv.DictReader(f)
    for row in r:
        nodes.append((int(row["flower"]), int(row["node"])))
nodes.sort(key=lambda t: t[0])

species = []
with open("iris.csv", newline="") as f:
    r = csv.DictReader(f)
    for row in r:
        species.append(row["Species"])

NROWS, NCOLS = 8, 5
W = np.array([[w[3], w[4], w[5], w[6]] for w in weights], dtype=float)  # 40 x 4

# U-matrix: mean Euclidean distance to direct neighbours (up/down/left/right)
def node_index(r, c):
    return r * NCOLS + c

U = np.zeros((NROWS, NCOLS))
for r in range(NROWS):
    for c in range(NCOLS):
        k = node_index(r, c)
        dists = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            rr, cc = r + dr, c + dc
            if 0 <= rr < NROWS and 0 <= cc < NCOLS:
                dists.append(np.linalg.norm(W[k] - W[node_index(rr, cc)]))
        U[r, c] = np.mean(dists) if dists else 0.0

# Component plane: petal length = w3
comp = np.zeros((NROWS, NCOLS))
for r in range(NROWS):
    for c in range(NCOLS):
        comp[r, c] = W[node_index(r, c), 2]

# Flower positions at their node, spread on a 3x3 sub-grid within the cell
# (deterministic, so no flower hides another; at most 9 flowers per node).
slots = [(-0.3, -0.3), (-0.3, 0.0), (-0.3, 0.3),
         (0.0, -0.3), (0.0, 0.0), (0.0, 0.3),
         (0.3, -0.3), (0.3, 0.0), (0.3, 0.3)]
counts = {}
xs, ys = [], []
for _, nd in nodes:
    slot = slots[counts.get(nd, 0) % len(slots)]
    counts[nd] = counts.get(nd, 0) + 1
    xs.append(weights[nd][2] + slot[0])
    ys.append(weights[nd][1] + slot[1])
xs = np.array(xs, dtype=float); ys = np.array(ys, dtype=float)

uniq_species = sorted(set(species))
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c5642"]
markers = ["o", "^", "s", "D", "v"]
style = {sp: (colors[i % len(colors)], markers[i % len(markers)]) for i, sp in enumerate(uniq_species)}

fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
extent = (-0.5, NCOLS - 0.5, -0.5, NROWS - 0.5)  # (left, right, bottom, top)

# Panel 1: U-matrix
ax = axes[0]
im = ax.imshow(U, origin="upper", aspect="equal", cmap="viridis")
ax.set_xticks(range(NCOLS)); ax.set_yticks(range(NROWS))
ax.set_xlabel("column"); ax.set_ylabel("row")
ax.set_title("U-matrix")
fig.colorbar(im, ax=ax, label="mean distance to neighbours")

# Panel 2: flowers on map
ax = axes[1]
ax.set_xlim(-0.5, NCOLS - 0.5); ax.set_ylim(NROWS - 0.5, -0.5)  # row 0 at top
ax.set_xticks(range(NCOLS)); ax.set_yticks(range(NROWS))
ax.set_xlabel("column"); ax.set_ylabel("row")
ax.set_title("Flowers on map")
ax.set_aspect("equal")
for sp in uniq_species:
    idx = [i for i, s in enumerate(species) if s == sp]
    ax.scatter(xs[idx], ys[idx], c=style[sp][0], marker=style[sp][1],
               s=28, edgecolors="white", linewidths=0.5, label=sp)
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), title="Species")

# Panel 3: component plane (petal length)
ax = axes[2]
im = ax.imshow(comp, origin="upper", aspect="equal", cmap="viridis")
ax.set_xticks(range(NCOLS)); ax.set_yticks(range(NROWS))
ax.set_xlabel("column"); ax.set_ylabel("row")
ax.set_title("Petal length")
fig.colorbar(im, ax=ax, label="petal length (z-scored)")

fig.tight_layout()
try:
    from llm_tools import check_figure
    check_figure(fig)
except Exception:
    pass
fig.savefig("map.png", dpi=100)
