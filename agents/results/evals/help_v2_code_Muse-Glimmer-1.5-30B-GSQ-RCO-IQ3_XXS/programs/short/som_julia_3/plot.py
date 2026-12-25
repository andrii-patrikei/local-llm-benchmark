import csv, math
import numpy as np
import matplotlib.pyplot as plt
from llm_tools import check_figure, jitter_in_cells

# Load weights: node,row,col,w1,w2,w3,w4
weights = np.zeros((40, 4))
rows = np.zeros(40, dtype=int)
cols = np.zeros(40, dtype=int)
with open("weights.csv") as f:
    r = csv.DictReader(f)
    for row in r:
        k = int(row["node"]); rows[k] = int(row["row"]); cols[k] = int(row["col"])
        weights[k] = [float(row["w1"]), float(row["w2"]), float(row["w3"]), float(row["w4"])]

# Load nodes: flower,node
best = {}
with open("nodes.csv") as f:
    r = csv.DictReader(f)
    for row in r:
        best[int(row["flower"])] = int(row["node"])

# Load iris species
species = []
with open("iris.csv") as f:
    r = csv.DictReader(f)
    for row in r:
        species.append(row["Species"].strip().strip('"'))
species = np.array(species)

# U-matrix: mean distance to direct (up/down/left/right) neighbours
U = np.zeros((8, 5))
for k in range(40):
    r, c = rows[k], cols[k]
    dists = []
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 8 and 0 <= nc < 5:
            nk = nr * 5 + nc
            dists.append(float(np.linalg.norm(weights[k] - weights[nk])))
    U[r, c] = float(np.mean(dists)) if dists else 0.0

petal = np.zeros((8, 5))
for k in range(40):
    petal[rows[k], cols[k]] = weights[k, 2]  # w3 = Petal.Length

cells = np.array([[cols[best[i]], rows[best[i]]] for i in range(150)], dtype=float)
rng = np.random.default_rng(42)
positions = jitter_in_cells(cells, rng)

fig, axes = plt.subplots(1, 3, figsize=(12, 4), gridspec_kw={"width_ratios": [1, 1.2, 1]})
# Panel 1: U-matrix
im1 = axes[0].imshow(U, origin="upper", extent=[-0.5, 4.5, 7.5, -0.5], cmap="viridis")
axes[0].set_title("U-matrix")
axes[0].set_xlabel("column"); axes[0].set_ylabel("row")
axes[0].set_xticks(range(5)); axes[0].set_yticks(range(8))
fig.colorbar(im1, ax=axes[0], label="mean neighbour distance")

# Panel 2: flowers on map, jittered deterministically within each cell
ax = axes[1]
style = {
    "setosa": ("#1f77b4", "o"),
    "versicolor": ("#ff7f0e", "s"),
    "virginica": ("#2ca02c", "D"),
}
for sp in ["setosa", "versicolor", "virginica"]:
    xs, ys = [], []
    for i in range(150):
        if species[i] != sp:
            continue
        xs.append(positions[i, 0]); ys.append(positions[i, 1])
    color, marker = style[sp]
    ax.scatter(xs, ys, c=color, marker=marker, s=28, edgecolors="black", linewidths=0.4, label=sp)
ax.set_title("Flowers on the map")
ax.set_xlabel("column"); ax.set_ylabel("row")
ax.set_xlim(-0.5, 4.5); ax.set_ylim(7.5, -0.5)  # row 0 at top
ax.set_xticks(range(5)); ax.set_yticks(range(8))
ax.grid(True, color="gray", linewidth=0.3, alpha=0.5)
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), title="Species")

# Panel 3: petal-length component plane
im3 = axes[2].imshow(petal, origin="upper", extent=[-0.5, 4.5, 7.5, -0.5], cmap="viridis")
axes[2].set_title("Petal length (w3)")
axes[2].set_xlabel("column"); axes[2].set_ylabel("row")
axes[2].set_xticks(range(5)); axes[2].set_yticks(range(8))
fig.colorbar(im3, ax=axes[2], label="petal length weight")

fig.tight_layout()
check_figure(fig)
fig.savefig("map.png", dpi=100)
print("wrote map.png")
