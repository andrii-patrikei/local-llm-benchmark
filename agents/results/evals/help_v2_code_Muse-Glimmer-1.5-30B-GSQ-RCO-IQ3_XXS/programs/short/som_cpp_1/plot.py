import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from llm_tools import check_figure

# Load weights
w = np.zeros((40, 4))
with open("weights.csv") as f:
    r = csv.DictReader(f)
    for row in r:
        k = int(row["node"])
        w[k] = [float(row["w1"]), float(row["w2"]), float(row["w3"]), float(row["w4"])]
rows = np.arange(40) // 5
cols = np.arange(40) % 5

# U-matrix
U = np.zeros(40)
for k in range(40):
    neigh = []
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        r, c = rows[k] + dr, cols[k] + dc
        if 0 <= r < 8 and 0 <= c < 5:
            neigh.append(r * 5 + c)
    if neigh:
        U[k] = np.mean([np.linalg.norm(w[k] - w[n]) for n in neigh])

# Nodes assignment and species
bmu = np.zeros(150, dtype=int)
with open("nodes.csv") as f:
    r = csv.DictReader(f)
    for row in r:
        bmu[int(row["flower"])] = int(row["node"])

species_list = []
with open("iris.csv") as f:
    r = csv.DictReader(f)
    for row in r:
        species_list.append(row["Species"])
species_list = np.array(species_list)
uniq_species = []
for s in species_list:
    if s not in uniq_species:
        uniq_species.append(s)
palette = {"setosa": ("#1f77b4", "o"), "versicolor": ("#ff7f0e", "^"), "virginica": ("#2ca02c", "s")}
# fallback generic
for i, s in enumerate(uniq_species):
    if s not in palette:
        palette[s] = (plt.cm.tab10(i), ["o", "^", "s", "D", "v"][i % 5])

# Deterministic grid jitter within each node's cell, so points do not hide each other
offsets = np.zeros((150, 2))
for k in range(40):
    idx = np.where(bmu == k)[0]
    n = len(idx)
    if n == 0:
        continue
    grid = int(np.ceil(np.sqrt(n)))
    for j, fi in enumerate(idx):
        gx = j % grid
        gy = j // grid
        offsets[fi, 0] = (gx - (grid - 1) / 2.0) * (0.85 / grid)
        offsets[fi, 1] = (gy - (grid - 1) / 2.0) * (0.85 / grid)

def draw_grid(ax, values, cmap, title):
    for k in range(40):
        r, c = rows[k], cols[k]
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=cmap(values[k]), edgecolor="white", linewidth=0.5))
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(-0.5, 7.5)
    ax.invert_yaxis()
    ax.set_xticks(range(5))
    ax.set_yticks(range(8))
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_title(title)
    ax.set_aspect("equal")

fig, axes = plt.subplots(1, 3, figsize=(10, 4.2))
# U-matrix
ax = axes[0]
cmap_u = plt.cm.viridis
draw_grid(ax, U, cmap_u, "U-matrix")
sm_u = plt.cm.ScalarMappable(cmap=cmap_u, norm=plt.Normalize(vmin=U.min(), vmax=U.max()))
fig.colorbar(sm_u, ax=ax, label="mean neighbour distance")

# Scatter
ax = axes[1]
ax.set_xlim(-0.5, 4.5); ax.set_ylim(-0.5, 7.5); ax.invert_yaxis()
ax.set_xticks(range(5)); ax.set_yticks(range(8))
ax.set_xlabel("column"); ax.set_ylabel("row")
ax.set_title("Flowers on map")
ax.set_aspect("equal")
for k in range(40):
    ax.add_patch(Rectangle((cols[k] - 0.5, rows[k] - 0.5), 1, 1, facecolor="#eeeeee", edgecolor="white", linewidth=0.5))
handles = []
for s in uniq_species:
    col, marker = palette[s]
    idx = np.where(species_list == s)[0]
    xs = cols[bmu[idx]] + offsets[idx, 0]
    ys = rows[bmu[idx]] + offsets[idx, 1]
    ax.scatter(xs, ys, color=col, marker=marker, s=30, edgecolors="white", linewidths=0.4, zorder=3)
    handles.append(Line2D([0], [0], marker=marker, color=col, markersize=8, linestyle="None", label=s))
ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), title="Species")

# Component plane petal length (w3)
ax = axes[2]
vals = w[:, 2]
cmap_p = plt.cm.viridis
draw_grid(ax, vals, cmap_p, "Petal length")
sm_p = plt.cm.ScalarMappable(cmap=cmap_p, norm=plt.Normalize(vmin=vals.min(), vmax=vals.max()))
fig.colorbar(sm_p, ax=ax, label="petal length (z-scored)")

fig.tight_layout()
check_figure(fig)
fig.savefig("map.png", dpi=100)
plt.close(fig)
