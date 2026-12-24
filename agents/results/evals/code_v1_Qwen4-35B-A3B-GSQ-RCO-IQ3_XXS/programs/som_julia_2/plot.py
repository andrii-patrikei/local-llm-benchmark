"""Three panels of the trained self-organizing map: U-matrix, flowers, component plane.

Reads: weights.csv, nodes.csv, results.json, iris.csv
Writes: map.png
"""
import csv
import json
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS, COLS = 8, 5
SPECIES = ["setosa", "versicolor", "virginica"]
COLOURS = {"setosa": "#d62728", "versicolor": "#1f77b4", "virginica": "#2ca02c"}
MARKERS = {"setosa": "o", "versicolor": "s", "virginica": "^"}

# check_figure is part of the plotting helpers when it is available; the
# picture must still be produced without it.
try:
    from llm_tools import check_figure
except Exception:                                    # pragma: no cover
    check_figure = None


def read_weights(path):
    """node,row,col,w1,w2,w3,w4 -> (row, col) index arrays and a 40 x 4 matrix."""
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    header, body = rows[0], [r for r in rows[1:] if r]
    assert header[:3] == ["node", "row", "col"], header
    node = np.array([int(r[0]) for r in body])
    row = np.array([int(r[1]) for r in body])
    col = np.array([int(r[2]) for r in body])
    W = np.array([[float(v) for v in r[3:7]] for r in body])
    assert len(body) == ROWS * COLS, len(body)
    assert np.array_equal(node, np.arange(ROWS * COLS))
    assert np.array_equal(row, node // COLS)
    assert np.array_equal(col, node % COLS)
    return row, col, W


def read_nodes(path):
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0][:2] == ["flower", "node"], rows[0]
    body = [r for r in rows[1:] if r]
    flower = np.array([int(r[0]) for r in body])
    node = np.array([int(r[1]) for r in body])
    assert np.array_equal(flower, np.arange(len(flower)))
    return flower, node


def read_iris(path):
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    species = [r[4].strip('"') for r in rows[1:] if r]
    return species


def cell_positions(count):
    """Deterministic offsets inside one cell, at least 0.2 apart, |offset| <= 0.35."""
    if count <= 1:
        return [(0.0, 0.0)]
    ncols = int(math.ceil(math.sqrt(count)))
    nrows = int(math.ceil(count / ncols))
    step = 0.7 / max(ncols, nrows)
    pts = []
    for i in range(count):
        r, c = divmod(i, ncols)
        pts.append(((c - (ncols - 1) / 2.0) * step, (r - (nrows - 1) / 2.0) * step))
    return pts


def flower_positions(node_of_flower):
    """(x, y) in cell units for every flower, spread inside its own cell."""
    xs = np.zeros(len(node_of_flower))
    ys = np.zeros(len(node_of_flower))
    for k in range(ROWS * COLS):
        idx = [i for i in range(len(node_of_flower)) if node_of_flower[i] == k]
        if not idx:
            continue
        offs = cell_positions(len(idx))
        for j, i in enumerate(idx):
            xs[i] = node_of_flower[i] % COLS + offs[j][0]
            ys[i] = node_of_flower[i] // COLS + offs[j][1]
    return xs, ys


def u_matrix(W):
    """Mean Euclidean distance of a node's weights to its direct neighbours."""
    grid = W.reshape(ROWS, COLS, 4)
    U = np.zeros((ROWS, COLS))
    for r in range(ROWS):
        for c in range(COLS):
            dists = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < ROWS and 0 <= cc < COLS:
                    dists.append(np.linalg.norm(grid[r, c] - grid[rr, cc]))
            U[r, c] = float(np.mean(dists))
    return U


def style_axes(ax, title):
    ax.set_xticks(np.arange(COLS))
    ax.set_yticks(np.arange(ROWS))
    ax.set_xlim(-0.5, COLS - 0.5)
    ax.set_ylim(ROWS - 0.5, -0.5)          # row 0 at the top in every panel
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_title(title)
    ax.set_aspect("equal")


def main():
    row, col, W = read_weights("weights.csv")
    flower, node = read_nodes("nodes.csv")
    species = read_iris("iris.csv")
    with open("results.json") as fh:
        results = json.load(fh)

    xs, ys = flower_positions(node)
    U = u_matrix(W)
    petal = W[:, 2]                        # w3 = petal length, z-scored

    fig = plt.figure(figsize=(11.0, 5.6), dpi=100)
    gs = fig.add_gridspec(
        nrows=1, ncols=6,
        width_ratios=[10, 1, 10, 0.6, 10, 1],
        wspace=0.06, left=0.07, right=0.985, top=0.88, bottom=0.20,
    )

    # ---- panel 1: U-matrix ----
    ax_u = fig.add_subplot(gs[0, 0])
    im_u = ax_u.imshow(U, cmap="viridis", origin="upper",
                       extent=(-0.5, COLS - 0.5, ROWS - 0.5, -0.5),
                       interpolation="nearest")
    style_axes(ax_u, "U-matrix (mean neighbour distance)")
    fig.colorbar(im_u, cax=fig.add_subplot(gs[0, 1]), label="mean distance")

    # ---- panel 2: the flowers on the map ----
    ax_f = fig.add_subplot(gs[0, 2])
    handles = []
    for s in SPECIES:
        idx = [i for i in range(len(flower)) if species[i] == s]
        ax_f.scatter(xs[idx], ys[idx], s=42, c=COLOURS[s], marker=MARKERS[s],
                     edgecolors="black", linewidths=0.4, label=s, zorder=3)
        handles.append(matplotlib.lines.Line2D([], [], color=COLOURS[s],
                                               marker=MARKERS[s], linestyle="",
                                               markerfacecolor=COLOURS[s],
                                               markeredgecolor="black",
                                               markersize=7, label=s))
    for k in range(ROWS * COLS):
        ax_f.add_patch(matplotlib.patches.Rectangle(
            (k % COLS - 0.5, k // COLS - 0.5), 1, 1, fill=False,
            edgecolor="0.75", linewidth=0.6, zorder=1))
    style_axes(ax_f, "Flowers at their best matching node")
    ax_f.grid(color="0.85", linewidth=0.6)
    ax_f.set_axisbelow(True)

    # ---- panel 3: component plane of petal length ----
    ax_c = fig.add_subplot(gs[0, 4])
    im_c = ax_c.imshow(petal.reshape(ROWS, COLS), cmap="coolwarm", origin="upper",
                       extent=(-0.5, COLS - 0.5, ROWS - 0.5, -0.5),
                       interpolation="nearest")
    style_axes(ax_c, "Component plane: petal length (z-scored)")
    fig.colorbar(im_c, cax=fig.add_subplot(gs[0, 5]), label="weight")

    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.06))
    fig.suptitle("Self-organizing map of the iris data (8 x 5 nodes, 10000 steps)",
                 fontsize=13)

    if check_figure is not None:
        problems = check_figure(fig)
        print("check_figure:", problems if problems else "no problems")

    fig.savefig("map.png")
    print("wrote map.png, qe=%.6f te=%.6f nodes_used=%d purity=%.6f"
          % (results["qe"], results["te"], results["nodes_used"], results["purity"]))


if __name__ == "__main__":
    main()
