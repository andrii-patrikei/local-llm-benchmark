"""Three-panel picture of the trained SOM: U-matrix, flower positions,
petal-length component plane."""
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS, COLS = 8, 5
N_NODES = ROWS * COLS

try:
    from llm_tools import check_figure
except ImportError:
    check_figure = None


def read_weights():
    W = np.zeros((N_NODES, 4))
    with open("weights.csv") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if not row:
                continue
            k = int(row[0])
            W[k] = [float(v) for v in row[3:7]]
    return W


def read_nodes():
    best = np.zeros(150, dtype=int)
    with open("nodes.csv") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if not row:
                continue
            best[int(row[0])] = int(row[1])
    return best


def read_species():
    species = []
    with open("iris.csv") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if row:
                species.append(row[4])
    return species


def main():
    W = read_weights()
    best = read_nodes()
    species = read_species()

    node_row = np.arange(N_NODES) // COLS
    node_col = np.arange(N_NODES) % COLS

    # ---- U-matrix: mean Euclidean distance to direct (4-) neighbours ----
    U = np.zeros((ROWS, COLS))
    for r in range(ROWS):
        for c in range(COLS):
            k = r * COLS + c
            ds = []
            if r > 0:
                ds.append(np.linalg.norm(W[k] - W[k - COLS]))
            if r < ROWS - 1:
                ds.append(np.linalg.norm(W[k] - W[k + COLS]))
            if c > 0:
                ds.append(np.linalg.norm(W[k] - W[k - 1]))
            if c < COLS - 1:
                ds.append(np.linalg.norm(W[k] - W[k + 1]))
            U[r, c] = float(np.mean(ds))

    # ---- flower positions: node centre plus a small deterministic spread ----
    # grid pattern inside the cell: neighbours stay far enough apart that no
    # marker hides another one
    fx = np.zeros(len(species))
    fy = np.zeros(len(species))
    for k in range(N_NODES):
        members = [i for i in range(len(species)) if best[i] == k]
        m = len(members)
        if m == 0:
            continue
        gx = int(np.ceil(np.sqrt(m)))
        gy = int(np.ceil(m / gx))
        sp = 0.7 / max(gx, gy)
        for j, i in enumerate(members):
            cx = j % gx
            cy = j // gx
            fx[i] = node_col[k] + (cx - (gx - 1) / 2.0) * sp
            fy[i] = node_row[k] + (cy - (gy - 1) / 2.0) * sp

    species_list = ["setosa", "versicolor", "virginica"]
    markers = {"setosa": "o", "versicolor": "s", "virginica": "^"}
    colors = {"setosa": "tab:green", "versicolor": "tab:orange",
              "virginica": "tab:purple"}

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 4.2), dpi=100)
    fig.subplots_adjust(wspace=0.35, left=0.06, right=0.90, top=0.82, bottom=0.09)

    def style(ax, title):
        ax.set_xticks(np.arange(COLS))
        ax.set_yticks(np.arange(ROWS))
        ax.set_title(title, fontsize=11)

    # panel 1: U-matrix (row 0 at top)
    im1 = axes[0].imshow(U, cmap="viridis", origin="upper",
                         interpolation="nearest")
    style(axes[0], "U-matrix")
    cb1 = fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    cb1.set_label("mean neighbour distance")

    # panel 2: flowers on the map, same orientation (row 0 at top)
    for s in species_list:
        idx = [i for i in range(len(species)) if species[i] == s]
        axes[1].scatter(fx[idx], fy[idx], c=colors[s], marker=markers[s],
                        s=32, edgecolors="k", linewidths=0.4,
                        label=s, alpha=0.9)
    axes[1].set_xlim(-0.6, COLS - 0.4)
    axes[1].set_ylim(ROWS - 0.4, -0.6)  # row 0 at top, like the imshow panels
    style(axes[1], "flowers at their best node")

    # panel 3: component plane of petal length (z-scored weight w3)
    im3 = axes[2].imshow(W[:, 2].reshape(ROWS, COLS), cmap="coolwarm",
                         origin="upper", interpolation="nearest")
    style(axes[2], "component plane: petal length")
    cb3 = fig.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)
    cb3.set_label("z-scored petal length")

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=True)

    if check_figure is not None:
        check_figure(fig)

    fig.savefig("map.png", bbox_inches="tight")
    print("map.png written, width target 1100 px (dpi 100, figsize 11x4.2)")


if __name__ == "__main__":
    main()