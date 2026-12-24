"""Draw the trained self-organizing map: U-matrix, flower positions, one component plane."""
import csv
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NROWS, NCOL = 8, 5
NR = NROWS          # rows of the map
NC = NCOL           # columns of the map


def read_rows(path):
    with open(path) as f:
        rows = [r for r in csv.reader(f) if r]
    return rows[0], rows[1:]


def unquote(s):
    return s.strip().strip('"').strip("'")


# ---------------- read the files written by som.R and the data ----------------
_, wbody = read_rows("weights.csv")
assert len(wbody) == NROWS * NCOL
W = np.array([[float(v) for v in r[3:7]] for r in wbody], dtype=float)
assert all(int(r[0]) == k and int(r[1]) == k // NC and int(r[2]) == k % NC
           for k, r in enumerate(wbody))

_, nbody = read_rows("nodes.csv")
assert len(nbody) == 150
node_of = np.array([int(r[1]) for r in nbody], dtype=int)
assert all(int(r[0]) == i for i, r in enumerate(nbody))

iheader, ibody = read_rows("iris.csv")
species = [unquote(r[4]) for r in ibody]
assert len(species) == 150

# ---------------- U-matrix: mean distance to the 4 direct neighbours --------
um = np.zeros((NR, NC))
for r in range(NR):
    for c in range(NC):
        k = r * NC + c
        ds = []
        for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= rr < NR and 0 <= cc < NC:
                ds.append(float(np.linalg.norm(W[k] - W[rr * NC + cc])))
        um[r, c] = sum(ds) / len(ds)

# ---------------- the figure ----------------
fig = plt.figure(figsize=(12.0, 5.4), dpi=90)     # 1080 x 486 pixels
gs = fig.add_gridspec(1, 3, left=0.06, right=0.90, top=0.855, bottom=0.24,
                      wspace=0.55)

# panel 1: U-matrix
ax1 = fig.add_subplot(gs[0, 0])
im1 = ax1.imshow(um, cmap="binary", origin="upper",
                 extent=[-0.5, NC - 0.5, NR - 0.5, -0.5], interpolation="nearest")
cb1 = fig.colorbar(im1, ax=ax1, shrink=0.85, pad=0.04)
cb1.set_label("mean distance to neighbours")
ax1.set_title("U-matrix")

# panel 2: the flowers on the map
ax2 = fig.add_subplot(gs[0, 1])
styles = [("o", "tab:blue"), ("s", "tab:red"), ("^", "tab:green")]
names = sorted(set(species))
style_of = {name: styles[i % len(styles)] for i, name in enumerate(names)}


def cell_offsets(m):
    """Deterministic spread of m flowers inside one cell."""
    g = int(math.ceil(math.sqrt(m)))
    step = 0.7 / g
    out = []
    for i in range(m):
        ri, ci = divmod(i, g)
        out.append(((ci - (g - 1) / 2.0) * step, (ri - (g - 1) / 2.0) * step))
    return out


offset_of = {}                       # flower index -> (column, row) data position
for k in range(NROWS * NCOL):
    members = [i for i in range(150) if node_of[i] == k]
    r, c = k // NC, k % NC
    offs = cell_offsets(len(members)) if members else []
    for i, (dx, dy) in zip(members, offs):
        offset_of[i] = (c + dx, r + dy)

for name in names:
    marker, colour = style_of[name]
    xs, ys = [], []
    for i in range(150):
        if species[i] != name:
            continue
        x, y = offset_of[node_of[i]]
        xs.append(x)
        ys.append(y)
    ax2.scatter(xs, ys, marker=marker, s=55, c=colour, edgecolors="white",
                linewidths=0.6, label=name, zorder=3)

ax2.set_xlim(-0.5, NC - 0.5)
ax2.set_ylim(NR - 0.5, -0.5)          # same orientation: row 0 on top
ax2.set_title("flowers on the map")

# panel 3: component plane, petal length
ax3 = fig.add_subplot(gs[0, 2])
im3 = ax3.imshow(W[:, 2].reshape(NR, NC), cmap="viridis", origin="upper",
                 extent=[-0.5, NC - 0.5, NR - 0.5, -0.5], interpolation="nearest")
cb3 = fig.colorbar(im3, ax=ax3, shrink=0.85, pad=0.04)
cb3.set_label("petal length weight")
ax3.set_title("component plane: petal length")

# row and column numbers on every panel, same orientation
for ax in (ax1, ax2, ax3):
    ax.set_xticks(range(NC))
    ax.set_yticks(range(NR))
    ax.set_xlabel("column")
    ax.set_ylabel("row")

# legend outside the data, below the three panels
handles, labels = ax2.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.17),
           ncol=len(labels), frameon=True, fontsize=10)

fig.suptitle("self-organizing map, 8 rows x 5 columns", fontsize=13)

try:
    from llm_tools import check_figure
    problems = check_figure(fig)
    for p in problems:
        print("figure problem:", p)
    if problems:
        raise SystemExit("layout problems, see above")
except ImportError:
    pass

fig.savefig("map.png")
print("map.png written, 1080 x 486 pixels")