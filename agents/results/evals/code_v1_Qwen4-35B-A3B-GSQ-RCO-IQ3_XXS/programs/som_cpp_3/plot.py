"""Draws the trained self-organizing map: U-matrix, flower assignment, one component plane."""
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROWS, COLS = 8, 5
OUT = "map.png"

# ---------- read the files produced by som ----------
weights = []
with open("weights.csv") as fh:
    rows = list(csv.reader(fh))
    assert rows[0] == ["node", "row", "col", "w1", "w2", "w3", "w4"], rows[0]
    for r in rows[1:]:
        weights.append((int(r[0]), int(r[1]), int(r[2]),
                        [float(r[3]), float(r[4]), float(r[5]), float(r[6])]))
assert len(weights) == 40
assert [w[0] for w in weights] == list(range(40))
assert all(w[1] == w[0] // COLS and w[2] == w[0] % COLS for w in weights)
W = np.array([w[3] for w in weights], dtype=float)          # shape (40, 4)

flowers_of_node = [[] for _ in range(ROWS * COLS)]
with open("nodes.csv") as fh:
    rows = list(csv.reader(fh))
    assert rows[0] == ["flower", "node"], rows[0]
    for r in rows[1:]:
        flowers_of_node[int(r[1])].append(int(r[0]))

species = []
with open("iris.csv") as fh:
    rows = list(csv.reader(fh))
    assert rows[0] == ["Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width", "Species"]
    for r in rows[1:]:
        species.append(r[4])
assert len(species) == 150

# ---------- U-matrix: mean distance to the direct neighbours ----------
def neighbours(k):
    r, c = k // COLS, k % COLS
    out = []
    for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
        if 0 <= rr < ROWS and 0 <= cc < COLS:
            out.append(rr * COLS + cc)
    return out

um = np.zeros((ROWS, COLS))
for k in range(ROWS * COLS):
    nb = neighbours(k)
    dists = [float(np.linalg.norm(W[k] - W[j])) for j in nb]
    um[k // COLS, k % COLS] = sum(dists) / len(dists)

# ---------- component plane: petal length = w3 ----------
petal = np.array([W[k][2] for k in range(ROWS * COLS)]).reshape(ROWS, COLS)

# ---------- scatter positions: spread inside the cell, deterministically ----------
xs = np.zeros(150)
ys = np.zeros(150)
for k in range(ROWS * COLS):
    members = sorted(flowers_of_node[k])
    g = max(1, int(math.ceil(math.sqrt(len(members))))) if members else 1
    step = 0.75 / g
    for i, fl in enumerate(members):
        gi, gj = divmod(i, g)
        xs[fl] = (k % COLS) + (gj - (g - 1) / 2.0) * step
        ys[fl] = (k // COLS) + (gi - (g - 1) / 2.0) * step

# ---------- drawing ----------
seen = []
for s in species:
    if s not in seen:
        seen.append(s)
colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
markers = ["o", "s", "^", "D", "v"]

fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.6))
fig.subplots_adjust(left=0.06, right=0.88, top=0.86, bottom=0.20, wspace=0.35)


def style(ax, title):
    ax.set_xlim(-0.5, COLS - 0.5)
    ax.set_ylim(ROWS - 0.5, -0.5)          # row 0 on top, as in imshow
    ax.set_xticks(np.arange(COLS))
    ax.set_yticks(np.arange(ROWS))
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_title(title)


im0 = axes[0].imshow(um, origin="upper", cmap="viridis", aspect="equal")
style(axes[0], "U-matrix")
cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)
cb0.set_label("mean distance to neighbours")

for sp_i, sp in enumerate(seen):
    idx = [i for i in range(150) if species[i] == sp]
    axes[1].scatter(xs[idx], ys[idx], s=42, c=colors[sp_i % len(colors)],
                    marker=markers[sp_i % len(markers)], edgecolors="black",
                    linewidths=0.4, label=sp, zorder=3)
for k in range(ROWS * COLS):
    axes[1].add_patch(plt.Rectangle((k % COLS - 0.5, k // COLS - 0.5), 1, 1,
                                    fill=False, edgecolor="0.75", linewidth=0.6))
style(axes[1], "flowers on the map (150)")

im2 = axes[2].imshow(petal, origin="upper", cmap="coolwarm", aspect="equal")
style(axes[2], "component plane: petal length (w3)")
cb2 = fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03)
cb2.set_label("petal length weight (z-score)")

handles = [Line2D([0], [0], marker=markers[i % len(markers)], color="w",
                  markerfacecolor=colors[i % len(colors)], markeredgecolor="black",
                  markersize=8, label=sp) for i, sp in enumerate(seen)]
fig.legend(handles=handles, loc="lower center", ncol=len(seen),
           bbox_to_anchor=(0.5, 0.0), frameon=True, title="species")

fig.suptitle("Self-organizing map of the iris data (8 x 5 nodes)", fontsize=13)

try:
    from llm_tools import check_figure
except ImportError:  # not available -> just draw
    def check_figure(fig):
        pass
check_figure(fig)
fig.savefig(OUT, dpi=100)
print("wrote", OUT)
