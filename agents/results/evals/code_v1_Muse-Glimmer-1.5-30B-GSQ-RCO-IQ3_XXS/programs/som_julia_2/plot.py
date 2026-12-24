import csv
import numpy as np
import matplotlib.pyplot as plt
from llm_tools import check_figure

def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))

weights = read_csv('weights.csv')
nodes = read_csv('nodes.csv')
iris = read_csv('iris.csv')

nrows, ncols = 8, 5
W = np.zeros((40, 4))
rows = np.zeros(40, dtype=int)
cols = np.zeros(40, dtype=int)
for r in weights:
    k = int(r['node']); rows[k] = int(r['row']); cols[k] = int(r['col'])
    W[k] = [float(r['w1']), float(r['w2']), float(r['w3']), float(r['w4'])]

# U-matrix: mean Euclidean distance to direct neighbours (up/down/left/right)
U = np.zeros((nrows, ncols))
for k in range(40):
    r, c = rows[k], cols[k]
    dists = []
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < nrows and 0 <= nc < ncols:
            nk = nr * ncols + nc
            dists.append(np.linalg.norm(W[k] - W[nk]))
    U[r, c] = np.mean(dists) if dists else 0.0

# Petal length component plane (w3)
petal = np.zeros((nrows, ncols))
for k in range(40):
    petal[rows[k], cols[k]] = W[k, 2]

fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), dpi=100,
                         gridspec_kw={'width_ratios': [1, 1.15, 1]})
extent = [-0.5, 4.5, 7.5, -0.5]  # left, right, bottom, top: row 0 at top

# Panel 1: U-matrix
ax = axes[0]
im = ax.imshow(U, extent=extent, aspect='equal', cmap='viridis')
ax.set_title('U-matrix')
ax.set_xlabel('Column'); ax.set_ylabel('Row')
ax.set_xticks(range(ncols)); ax.set_yticks(range(nrows))
ax.set_xlim(-0.5, 4.5); ax.set_ylim(7.5, -0.5)
fig.colorbar(im, ax=ax, label='Mean distance to neighbours')

# Panel 2: flowers on the map
ax = axes[1]
# deterministic offsets within each cell, indexed by order within that node
offsets = []
_seen = {}
for row in nodes:
    k = int(row['node'])
    j = _seen.get(k, 0)
    _seen[k] = j + 1
    offsets.append((((j % 3) - 1) * 0.22, ((j // 3) - 1) * 0.22))
style = {
    'setosa': ('o', 'tab:blue'),
    'versicolor': ('^', 'tab:orange'),
    'virginica': ('s', 'tab:green'),
}
for species in ['setosa', 'versicolor', 'virginica']:
    xs, ys = [], []
    for i, row in enumerate(iris):
        if row['Species'] != species:
            continue
        k = int(nodes[i]['node'])
        dx, dy = offsets[i]
        xs.append(cols[k] + dx)
        ys.append(rows[k] + dy)
    marker, color = style[species]
    ax.scatter(xs, ys, marker=marker, color=color, s=28, edgecolors='black',
               linewidths=0.4, label=species)
ax.set_title('Flowers on the map')
ax.set_xlabel('Column'); ax.set_ylabel('Row')
ax.set_xticks(range(ncols)); ax.set_yticks(range(nrows))
ax.set_xlim(-0.5, 4.5); ax.set_ylim(7.5, -0.5)
ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), title='Species')

# Panel 3: petal length component plane
ax = axes[2]
im = ax.imshow(petal, extent=extent, aspect='equal', cmap='viridis')
ax.set_title('Petal length (w3)')
ax.set_xlabel('Column'); ax.set_ylabel('Row')
ax.set_xticks(range(ncols)); ax.set_yticks(range(nrows))
ax.set_xlim(-0.5, 4.5); ax.set_ylim(7.5, -0.5)
fig.colorbar(im, ax=ax, label='Petal length weight')

fig.tight_layout()
check_figure(fig)
fig.savefig('map.png')
print('wrote map.png')
