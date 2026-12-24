"""Draw map.png from weights.csv, nodes.csv and iris.csv."""

import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROWS, COLS = 8, 5
try:  # optional helper, only present in the development folder
    from llm_tools import check_figure
except Exception:  # pragma: no cover
    def check_figure(fig):
        pass


def read_weights():
    with open("weights.csv") as fh:
        rows = list(csv.reader(fh))
    head = rows[0]
    assert head == ["node", "row", "col", "w1", "w2", "w3", "w4"], head
    w = np.array([[float(v) for v in r[3:7]] for r in rows[1:]])
    node = np.array([int(r[0]) for r in rows[1:]])
    row = np.array([int(r[1]) for r in rows[1:]])
    col = np.array([int(r[2]) for r in rows[1:]])
    assert len(w) == ROWS * COLS
    return w, node, row, col


def read_nodes():
    with open("nodes.csv") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["flower", "node"], rows[0]
    return np.array([int(r[1]) for r in rows[1:]])


def read_species():
    with open("iris.csv") as fh:
        rows = list(csv.reader(fh))
    return [r[4] for r in rows[1:]]


def umatrix(w):
    grid = w.reshape(ROWS, COLS, 4)
    u = np.zeros((ROWS, COLS))
    for r in range(ROWS):
        for c in range(COLS):
            dists = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < ROWS and 0 <= cc < COLS:
                    dists.append(np.linalg.norm(grid[r, c] - grid[rr, cc]))
            u[r, c] = float(np.mean(dists)) if dists else 0.0
    return u


def main():
    w, node, row, col = read_weights()
    best = read_nodes()
    species = read_species()
    grid = w.reshape(ROWS, COLS, 4)
    u = umatrix(w)

    extent = [-0.5, COLS - 0.5, ROWS - 0.5, -0.5]  # row 0 on top

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 5.6), dpi=100)
    fig.subplots_adjust(left=0.06, right=0.90, top=0.86, bottom=0.20, wspace=0.35)

    # ---- panel 1: U-matrix ------------------------------------------------
    ax = axes[0]
    im = ax.imshow(u, cmap="viridis", origin="upper", extent=extent, aspect="equal")
    ax.set_title("U-matrix")
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_xticks(np.arange(COLS))
    ax.set_yticks(np.arange(ROWS))
    cb = fig.colorbar(im, ax=ax, pad=0.03)
    cb.set_label("mean distance to neighbours")

    # ---- panel 2: the flowers on the map ----------------------------------
    ax = axes[1]
    ax.set_title("Flowers at their best node")
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])  # row 0 on top, as in the other panels
    ax.set_xticks(np.arange(COLS))
    ax.set_yticks(np.arange(ROWS))

    # spread the flowers of one node over its cell on a small grid, so that no
    # flower hides another one (deterministic)
    pos = {}
    for k in range(ROWS * COLS):
        members = sorted(i for i in range(len(species)) if int(best[i]) == k)
        n = len(members)
        if n == 0:
            continue
        g = int(math.ceil(math.sqrt(n)))
        step = 0.8 / g
        start = -0.4 + 0.5 * step
        for p, i in enumerate(members):
            pos[i] = (int(col[k]) + start + (p % g) * step,
                      int(row[k]) + start + (p // g) * step)

    names = sorted(set(species))
    palette = [("tab:red", "o"), ("tab:green", "s"), ("tab:purple", "^"),
               ("tab:orange", "D")]
    handles = []
    for si, name in enumerate(names):
        color, marker = palette[si % len(palette)]
        idx = [i for i in range(len(species)) if species[i] == name]
        xs = [pos[i][0] for i in idx]
        ys = [pos[i][1] for i in idx]
        h = ax.scatter(xs, ys, c=color, marker=marker, s=48,
                       edgecolors="white", linewidths=0.6, label=name, zorder=3)
        handles.append(h)

    fig.legend(handles=handles, labels=names, loc="lower center", ncol=len(names),
               frameon=True, bbox_to_anchor=(0.5, 0.02))

    # ---- panel 3: component plane of petal length -------------------------
    ax = axes[2]
    comp = grid[:, :, 2]  # w3 = petal length
    im = ax.imshow(comp, cmap="coolwarm", origin="upper", extent=extent, aspect="equal")
    ax.set_title("Component plane: petal length")
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_xticks(np.arange(COLS))
    ax.set_yticks(np.arange(ROWS))
    cb = fig.colorbar(im, ax=ax, pad=0.03)
    cb.set_label("petal length (z-score)")

    check_figure(fig)
    fig.savefig("map.png")
    print("wrote map.png")


if __name__ == "__main__":
    main()
