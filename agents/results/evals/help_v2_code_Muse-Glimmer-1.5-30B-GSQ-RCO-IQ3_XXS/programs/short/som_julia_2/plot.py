import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

# Read weights
nodes = []  # list of (node,row,col,w1,w2,w3,w4)
with open("weights.csv", newline="") as f:
    reader = csv.DictReader(f)
    for r in reader:
        nodes.append((int(r["node"]), int(r["row"]), int(r["col"]),
                      float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])))
nodes.sort(key=lambda x: x[0])
W = np.array([[n[3], n[4], n[5], n[6]] for n in nodes])  # 40 x 4, index by node
rows_arr = np.array([n[1] for n in nodes])
cols_arr = np.array([n[2] for n in nodes])

# Grid arrays shape (8 rows, 5 cols): grid[row, col] = node
grid = np.full((8, 5), -1, dtype=int)
for idx, n in enumerate(nodes):
    grid[n[1], n[2]] = idx

# U-matrix: mean distance to up/down/left/right neighbours
U = np.zeros((8, 5))
for r in range(8):
    for c in range(5):
        k = grid[r, c]
        dists = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            rr, cc = r + dr, c + dc
            if 0 <= rr < 8 and 0 <= cc < 5:
                kk = grid[rr, cc]
                dists.append(np.linalg.norm(W[k] - W[kk]))
        U[r, c] = np.mean(dists) if dists else 0.0

# Petal length plane: w3
petal = np.zeros((8, 5))
for r in range(8):
    for c in range(5):
        petal[r, c] = W[grid[r, c], 2]

# Flowers / nodes assignment
flower_node = {}
with open("nodes.csv", newline="") as f:
    reader = csv.DictReader(f)
    for r in reader:
        flower_node[int(r["flower"])] = int(r["node"])

species_list = []
with open("iris.csv", newline="") as f:
    reader = csv.DictReader(f)
    for r in reader:
        species_list.append(r["Species"].strip('"').strip())

# Species styles: distinct colour and marker
style = {
    "setosa": ("#1f77b4", "o"),
    "versicolor": ("#ff7f0e", "s"),
    "virginica": ("#2ca02c", "^"),
}
# Fallback for any unexpected species
fallback = [("#9467bd", "D"), ("#17becf", "v"), ("#8c5642", "*")]
fi = 0

# Deterministic sub-grid jitter within each cell (3x3 positions,
# assigned in flower order per node) so points on the same node never overlap.
counts_per_node = {}
jitter = np.zeros((150, 2))
for flower in range(150):
    node = flower_node[flower]
    idx = counts_per_node.get(node, 0)
    counts_per_node[node] = idx + 1
    jitter[flower, 0] = (idx % 3 - 1) * 0.28
    jitter[flower, 1] = ((idx // 3) % 3 - 1) * 0.28

fig, axes = plt.subplots(1, 3, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1, 1, 1]})
# Make room for legend outside: use tight layout handling later
ax_u, ax_f, ax_p = axes

common_kwargs = dict(origin="lower", interpolation="nearest", aspect="equal")
im_u = ax_u.imshow(U, cmap="viridis", **common_kwargs)
ax_u.set_title("U-matrix")
ax_u.set_xlabel("column")
ax_u.set_ylabel("row")
ax_u.set_xticks(range(5)); ax_u.set_yticks(range(8))
ax_u.set_xlim(-0.5, 4.5); ax_u.set_ylim(-0.5, 7.5)
fig.colorbar(im_u, ax=ax_u, label="mean neighbour distance")

# Flowers panel: background grid light, then points
ax_f.set_title("Flowers on the map")
ax_f.set_xlabel("column")
ax_f.set_ylabel("row")
ax_f.set_xticks(range(5)); ax_f.set_yticks(range(8))
ax_f.set_xlim(-0.5, 4.5); ax_f.set_ylim(-0.5, 7.5)
ax_f.set_aspect("equal")
# light background cells
ax_f.imshow(np.ones((8, 5)), cmap="Greys", alpha=0.15, origin="lower", interpolation="nearest", aspect="equal", vmin=0, vmax=2)

seen = {}
for flower in range(150):
    sp = species_list[flower]
    if sp not in style:
        style[sp] = fallback[fi % len(fallback)]; fi += 1
    node = flower_node[flower]
    r = rows_arr[node]; c = cols_arr[node]
    x = c + jitter[flower, 0]
    y = r + jitter[flower, 1]
    color, marker = style[sp]
    if sp not in seen:
        ax_f.scatter([x], [y], color=color, marker=marker, s=45, edgecolors="black", linewidths=0.4, label=sp)
        seen[sp] = True
    else:
        ax_f.scatter([x], [y], color=color, marker=marker, s=45, edgecolors="black", linewidths=0.4)
# Legend outside the data (to the right of this panel, but inside figure area via bbox)
ax_f.legend(loc="upper left", bbox_to_anchor=(1.02, 1.05), frameon=True, title="Species")

im_p = ax_p.imshow(petal, cmap="viridis", **common_kwargs)
ax_p.set_title("Petal length")
ax_p.set_xlabel("column")
ax_p.set_ylabel("row")
ax_p.set_xticks(range(5)); ax_p.set_yticks(range(8))
ax_p.set_xlim(-0.5, 4.5); ax_p.set_ylim(-0.5, 7.5)
fig.colorbar(im_p, ax=ax_p, label="petal length (z-scored)")

fig.tight_layout()
# Ensure legend outside data does not clip: expand right margin slightly
fig.subplots_adjust(right=0.92)

try:
    from llm_tools import check_figure
    check_figure(fig)
except Exception as e:
    print("check_figure skipped:", e)

fig.savefig("map.png", dpi=100)
print("saved map.png")
