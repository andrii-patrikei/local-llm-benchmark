import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Load weights
with open('weights.csv', newline='') as f:
    reader = csv.DictReader(f)
    rows = list(reader)
rows_sorted = sorted(rows, key=lambda r: int(r['node']))
W = np.array([[float(r['w1']), float(r['w2']), float(r['w3']), float(r['w4'])] for r in rows_sorted], dtype=np.float64)
n_rows = 8
n_cols = 5

# Load nodes
with open('nodes.csv', newline='') as f:
    reader = csv.DictReader(f)
    node_of_flower = {}
    for r in reader:
        node_of_flower[int(r['flower'])] = int(r['node'])

# Load iris species
with open('iris.csv', newline='') as f:
    reader = csv.reader(f)
    next(reader)
    species_list = []
    for r in reader:
        if r:
            species_list.append(r[4].strip().strip('"'))
# species order as encountered
species_order = []
for s in species_list:
    if s not in species_order:
        species_order.append(s)

# U-matrix: mean distance to direct neighbours (up/down/left/right)
U = np.zeros((n_rows, n_cols))
for r in range(n_rows):
    for c in range(n_cols):
        k = r * n_cols + c
        neigh = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            rr, cc = r + dr, c + dc
            if 0 <= rr < n_rows and 0 <= cc < n_cols:
                neigh.append(rr * n_cols + cc)
        dists = [np.linalg.norm(W[k] - W[nb]) for nb in neigh]
        U[r, c] = float(np.mean(dists))

# Component plane: petal length = w3
comp = np.zeros((n_rows, n_cols))
for r in range(n_rows):
    for c in range(n_cols):
        comp[r, c] = W[r * n_cols + c, 2]

fig, axes = plt.subplots(1, 3, figsize=(12, 5), dpi=100)
ax0, ax1, ax2 = axes

def setup_grid(ax, title):
    ax.set_title(title)
    ax.set_xlabel('column')
    ax.set_ylabel('row')
    ax.set_xticks(range(n_cols))
    ax.set_yticks(range(n_rows))
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)  # row 0 at top
    ax.set_aspect('equal')

# Panel 1: U-matrix
setup_grid(ax0, 'U-matrix')
im0 = ax0.imshow(U, origin='upper', interpolation='nearest', cmap='viridis')
ax0.set_xticks(range(n_cols)); ax0.set_yticks(range(n_rows))
cbar0 = fig.colorbar(im0, ax=ax0)
cbar0.set_label('mean neighbour distance')

# Panel 2: flowers on map
setup_grid(ax1, 'Flowers on map')
# deterministic jitter within cell: spread by position among flowers sharing node,
# plus a deterministic hash offset to avoid exact overlaps
from collections import defaultdict
by_node = defaultdict(list)
for flower in range(len(species_list)):
    by_node[node_of_flower[flower]].append(flower)

# style per species
style = {
    'setosa': ('o', '#1f77b4'),
    'versicolor': ('^', '#ff7f0e'),
    'virginica': ('s', '#2ca02c'),
}
# fallback styles for unexpected species
fallbacks = [('D', '#9467bd'), ('*', '#17becf'), ('v', '#8c5642')]
fallback_idx = 0

for sp in species_order:
    if sp not in style:
        style[sp] = fallbacks[fallback_idx % len(fallbacks)]
        fallback_idx += 1
    marker, color = style[sp]
    xs, ys = [], []
    for flower in range(len(species_list)):
        if species_list[flower] != sp:
            continue
        node = node_of_flower[flower]
        r, c = divmod(node, n_cols)
        # index among same-node flowers
        idx = by_node[node].index(flower)
        # grid spread: up to 4x4 subcells, deterministic
        gx = idx % 4
        gy = idx // 4
        # offsets in -0.3..0.3
        dx = -0.3 + gx * 0.2
        dy = -0.3 + gy * 0.2
        # tiny deterministic jitter based on flower to break ties if many share subcell
        dx += (((flower * 37) % 5) - 2) * 0.01
        dy += (((flower * 53) % 5) - 2) * 0.01
        xs.append(c + dx)
        ys.append(r + dy)
    ax1.scatter(xs, ys, marker=marker, c=color, edgecolors='black', linewidths=0.4, s=45, label=sp, zorder=3)
# legend outside data (right of this panel)
ax1.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), title='Species')

# Panel 3: component plane petal length
setup_grid(ax2, 'Petal length (w3)')
im2 = ax2.imshow(comp, origin='upper', interpolation='nearest', cmap='viridis')
ax2.set_xticks(range(n_cols)); ax2.set_yticks(range(n_rows))
cbar2 = fig.colorbar(im2, ax=ax2)
cbar2.set_label('petal length weight')

fig.tight_layout()
from llm_tools import check_figure
check_figure(fig)
fig.savefig('map.png')
plt.close(fig)
print("wrote map.png")
