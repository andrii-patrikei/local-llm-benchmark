"""plot.py -- three panels of the trained self-organizing map.

reads : weights.csv, nodes.csv, results.json, iris.csv
writes: map.png
"""
import csv
import json
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NR, NC = 8, 5                      # rows and columns of the map
EXTENT = [-0.5, NC - 0.5, NR - 0.5, -0.5]     # left, right, bottom, top


def read_weights():
    W = np.zeros((NR * NC, 4))
    rows_cols = []
    with open("weights.csv") as fh:
        for r in csv.DictReader(fh):
            k = int(r["node"])
            rows_cols.append((k, int(r["row"]), int(r["col"])))
            for j in range(4):
                W[k, j] = float(r["w%d" % (j + 1)])
    rows_cols.sort()
    assert [k for k, _, _ in rows_cols] == list(range(NR * NC))
    return W


def read_nodes():
    best = []
    with open("nodes.csv") as fh:
        for r in csv.DictReader(fh):
            best.append(int(r["node"]))
    return best


def read_species():
    sp = []
    with open("iris.csv") as fh:
        for r in csv.DictReader(fh):
            sp.append(r["Species"])
    return sp


def u_matrix(W):
    """mean Euclidean distance from a node to its direct neighbours (up, down,
    left, right); border nodes only average over the neighbours they have."""
    U = np.zeros((NR, NC))
    for r in range(NR):
        for c in range(NC):
            d = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < NR and 0 <= cc < NC:
                    d.append(np.linalg.norm(W[r * NC + c] - W[rr * NC + cc]))
            U[r, c] = float(np.mean(d))
    return U


def in_cell_spread(best):
    """deterministic offsets inside the cell so that no flower hides another"""
    groups = {}
    for flower, node in enumerate(best):
        groups.setdefault(node, []).append(flower)
    offset = {}
    for node, flowers in groups.items():
        m = len(flowers)
        side = max(1, int(math.ceil(math.sqrt(m))))
        span = 0.32 if m > 1 else 0.0
        steps = np.linspace(-span, span, side) if side > 1 else np.array([0.0])
        for i, flower in enumerate(flowers):
            ri, ci = divmod(i, side)
            offset[flower] = (float(steps[ci]), float(steps[ri]))
    return offset


def style_axes(ax, title):
    ax.set_xlim(EXTENT[0], EXTENT[1])
    ax.set_ylim(EXTENT[3], EXTENT[2])          # row 0 at the top
    ax.set_xticks(range(NC))
    ax.set_yticks(range(NR))
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11)


def main():
    W = read_weights()
    best = read_nodes()
    species = read_species()
    results = json.load(open("results.json"))

    fig = plt.figure(figsize=(11.6, 4.9), dpi=100)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.0, 0.40, 1.0], wspace=0.45)
    ax_u = fig.add_subplot(gs[0, 0])
    ax_f = fig.add_subplot(gs[0, 1])
    ax_legend = fig.add_subplot(gs[0, 2])       # room for the legend
    ax_legend.axis("off")
    ax_c = fig.add_subplot(gs[0, 3])
    axes = (ax_u, ax_f, ax_c)

    # ---- 1. U-matrix -------------------------------------------------------
    ax = ax_u
    U = u_matrix(W)
    im = ax.imshow(U, origin="upper", extent=EXTENT, cmap="viridis")
    style_axes(ax, "U-matrix\n(mean distance to neighbours)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("mean distance to neighbours", fontsize=9)

    # ---- 2. the flowers on the map ----------------------------------------
    ax = axes[1]
    offset = in_cell_spread(best)
    order_of_species = sorted(set(species))
    styles = {"setosa": ("tab:blue", "o", "circle"),
              "versicolor": ("tab:orange", "s", "square"),
              "virginica": ("tab:green", "^", "triangle")}
    handles = []
    for s in order_of_species:
        color, marker, label = styles[s]
        xs, ys = [], []
        for i, sp in enumerate(species):
            if sp == s:
                node = best[i]
                dx, dy = offset[i]
                xs.append(node % NC + dx)
                ys.append(node // NC + dy)
        handles.append(ax.plot(xs, ys, color=color, marker=marker,
                               linestyle="none", markersize=6,
                               label="%s (%d)" % (label, len(xs)))[0])
    style_axes(ax, "flowers on the map\n(8 rows x 5 columns)")
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
              fontsize=9, title="species", borderaxespad=0)

    # ---- 3. component plane: petal length ----------------------------------
    ax = axes[2]
    petal = W[:, 2].reshape(NR, NC)           # w3 = Petal.Length (z-scored)
    im = ax.imshow(petal, origin="upper", extent=EXTENT, cmap="viridis")
    style_axes(ax, "component plane\npetal length (z-score)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("petal length (z-score)", fontsize=9)

    fig.suptitle("self-organizing map of iris   qe = %.4f, te = %.4f, "
                 "nodes used = %d, purity = %.3f"
                 % (results["qe"], results["te"], results["nodes_used"],
                    results["purity"]), fontsize=12)
    fig.subplots_adjust(top=0.86, bottom=0.10, left=0.05, right=0.855)

    try:
        from llm_tools import check_figure
        check_figure(fig)
    except ImportError:
        pass

    fig.savefig("map.png")
    w_px, h_px = (np.round(fig.get_size_inches() * fig.dpi)).astype(int)
    print("map.png written: %d x %d px" % (w_px, h_px))


if __name__ == "__main__":
    main()