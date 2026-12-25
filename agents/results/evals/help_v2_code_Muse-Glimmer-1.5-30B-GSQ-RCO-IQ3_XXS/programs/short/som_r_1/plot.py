import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure

# Read inputs and results produced by som.R
iris = np.genfromtxt("iris.csv", delimiter=",", skip_header=1,
                     usecols=(0, 1, 2, 3), dtype=float)
species = np.genfromtxt("iris.csv", delimiter=",", skip_header=1,
                        usecols=(4,), dtype=str)
species = np.array([s.strip('"') for s in species])
wdata = np.genfromtxt("weights.csv", delimiter=",", skip_header=1,
                      usecols=(0, 1, 2, 3, 4, 5, 6), dtype=float)
ndata = np.genfromtxt("nodes.csv", delimiter=",", skip_header=1,
                      usecols=(0, 1), dtype=int)

# weights indexed by node 0..39 (file is in node order)
W = wdata[:, 3:7]          # shape (40, 4)
rows = wdata[:, 1].astype(int)
cols = wdata[:, 2].astype(int)
assert np.array_equal(rows, np.array([k // 5 for k in range(40)]))
assert np.array_equal(cols, np.array([k % 5 for k in range(40)]))
# Grid arrays [row, col] (row 0 at top when displayed with origin='upper')
Wgrid = W.reshape(8, 5, 4)

def neighbour_dist(a, b):
    return float(np.linalg.norm(a - b))

# U-matrix: mean distance to direct (up/down/left/right) neighbours
U = np.zeros((8, 5))
for r in range(8):
    for c in range(5):
        ds = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < 8 and 0 <= cc < 5:
                ds.append(neighbour_dist(Wgrid[r, c], Wgrid[rr, cc]))
        U[r, c] = np.mean(ds)

component = Wgrid[:, :, 2]  # petal length (third measurement)

# Deterministic offsets inside each cell: flowers sharing a node are
# placed on a 3x3 grid (offsets -0.28, 0, 0.28), in flower order,
# so no flower hides another. At most 9 flowers share a node.
grid_offsets = [(-0.28, -0.28), (-0.28, 0.0), (-0.28, 0.28),
                (0.0, -0.28), (0.0, 0.0), (0.0, 0.28),
                (0.28, -0.28), (0.28, 0.0), (0.28, 0.28)]
counts = {}
xs = np.zeros(150); ys = np.zeros(150)
for i, node in enumerate(ndata[:, 1]):
    idx = counts.get(node, 0); counts[node] = idx + 1
    dx, dy = grid_offsets[idx % 9]
    xs[i] = cols[node] + dx; ys[i] = rows[node] + dy

species_order = ["setosa", "versicolor", "virginica"]
colors = {"setosa": "#1f77b4", "versicolor": "#ff7f0e", "virginica": "#2ca02c"}
markers = {"setosa": "o", "versicolor": "s", "virginica": "^"}

fig, axes = plt.subplots(1, 3, figsize=(12, 5.5))
fig.subplots_adjust(left=0.06, right=0.92, top=0.88, bottom=0.32, wspace=0.35)

# Panel 1: U-matrix
ax = axes[0]
im = ax.imshow(U, origin="upper", interpolation="nearest")
ax.set_title("U-matrix")
ax.set_xlabel("column"); ax.set_ylabel("row")
ax.set_xticks(range(5)); ax.set_yticks(range(8))
ax.set_xticklabels(range(5)); ax.set_yticklabels(range(8))
fig.colorbar(im, ax=ax, label="Mean neighbour distance")

# Panel 2: flowers on the map
ax = axes[1]
ax.set_title("Flowers on the map")
ax.set_xlabel("column"); ax.set_ylabel("row")
ax.set_xlim(-0.5, 4.5); ax.set_ylim(7.5, -0.5)  # row 0 at top
ax.set_xticks(range(5)); ax.set_yticks(range(8))
ax.set_xticklabels(range(5)); ax.set_yticklabels(range(8))
for sp in species_order:
    mask = species == sp
    ax.scatter(xs[mask], ys[mask], c=colors[sp], marker=markers[sp],
               s=20, edgecolors="black", linewidths=0.4, label=sp, zorder=3)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), title="Species")

# Panel 3: component plane (petal length)
ax = axes[2]
im2 = ax.imshow(component, origin="upper", interpolation="nearest")
ax.set_title("Component plane: petal length")
ax.set_xlabel("column"); ax.set_ylabel("row")
ax.set_xticks(range(5)); ax.set_yticks(range(8))
ax.set_xticklabels(range(5)); ax.set_yticklabels(range(8))
fig.colorbar(im2, ax=ax, label="Petal length weight")

fig.suptitle("Self-organizing map (8 x 5)")
check_figure(fig)
fig.savefig("map.png", dpi=100)
print("wrote map.png")
