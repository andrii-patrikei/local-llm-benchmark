"""Three-panel picture of the trained self-organizing map."""
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROWS, COLS = 8, 5
NNODES = ROWS * COLS


def read_weights():
    with open("weights.csv", newline="") as f:
        r = csv.reader(f)
        next(r)
        W = np.zeros((NNODES, 4), dtype=float)
        for row in r:
            if not row:
                continue
            k = int(row[0])
            W[k] = [float(row[3]), float(row[4]), float(row[5]), float(row[6])]
    return W


def read_nodes():
    with open("nodes.csv", newline="") as f:
        r = csv.reader(f)
        next(r)
        best = []
        for row in r:
            if not row:
                continue
            best.append(int(row[1]))
    return best


def read_iris():
    with open("iris.csv", newline="") as f:
        rows = list(csv.reader(f))
    species = [r[4] for r in rows[1:]]
    return species


def umatrix(W):
    """Mean Euclidean distance between the weights of a node and its
    direct neighbours (up, down, left, right)."""
    U = np.zeros((ROWS, COLS), dtype=float)
    for i in range(ROWS):
        for j in range(COLS):
            k = i * COLS + j
            dists = []
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ii, jj = i + di, j + dj
                if 0 <= ii < ROWS and 0 <= jj < COLS:
                    m = ii * COLS + jj
                    dists.append(math.sqrt(float(((W[k] - W[m]) ** 2).sum())))
            U[i, j] = sum(dists) / len(dists)
    return U


def main():
    W = read_weights()
    best = read_nodes()
    species = read_iris()

    U = umatrix(W)
    petal = W[:, 2].reshape(ROWS, COLS)

    colors = {"setosa": "tab:red", "versicolor": "tab:green", "virginica": "tab:blue"}
    markers = {"setosa": "o", "versicolor": "s", "virginica": "^"}
    names = sorted(colors)

    fig, axes = plt.subplots(1, 3, figsize=(12, 5.5), dpi=95,
                             gridspec_kw={"width_ratios": [1, 1.4, 1]})

    # --- panel 1: U-matrix ---
    ax = axes[0]
    im0 = ax.imshow(U, cmap="viridis", origin="lower",
                    extent=(-0.5, COLS - 0.5, -0.5, ROWS - 0.5), aspect="equal")
    ax.set_title("U-matrix\nmean neighbour distance")
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_xticks(np.arange(COLS))
    ax.set_yticks(np.arange(ROWS))
    cb0 = fig.colorbar(im0, ax=ax, label="distance", pad=0.06)

    # --- panel 2: flowers on the map ---
    ax = axes[1]
    by_node = {}
    for i, k in enumerate(best):
        by_node.setdefault(k, []).append(i)
    golden = math.pi * (3 - math.sqrt(5))
    for k, members in sorted(by_node.items()):
        n = len(members)
        cx = (k % COLS)
        cy = (k // COLS)
        for m, i in enumerate(members):
            r = 0.32 * math.sqrt((m + 0.5) / n)
            th = m * golden
            ax.scatter(cx + r * math.cos(th), cy + r * math.sin(th),
                       c=colors[species[i]], marker=markers[species[i]],
                       s=45, edgecolors="black", linewidths=0.4, zorder=3)
    ax.set_xlim(-0.5, COLS - 0.5)
    ax.set_ylim(-0.5, ROWS - 0.5)
    ax.set_aspect("equal")
    ax.set_title("150 flowers at their best node\n(spread within the cell)")
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_xticks(np.arange(COLS))
    ax.set_yticks(np.arange(ROWS))
    ax.grid(True, color="0.8", linewidth=0.5)
    handles = [plt.Line2D([], [], color=colors[s], marker=markers[s],
                          linestyle="none", markersize=8,
                          markeredgecolor="black", label=s) for s in names]
    ax.legend(handles=handles, title="Species", loc="upper left",
              bbox_to_anchor=(1.02, 1.0), borderaxespad=0)

    # --- panel 3: component plane, petal length ---
    ax = axes[2]
    im2 = ax.imshow(petal, cmap="viridis", origin="lower",
                    extent=(-0.5, COLS - 0.5, -0.5, ROWS - 0.5), aspect="equal")
    ax.set_title("Component plane\npetal length")
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_xticks(np.arange(COLS))
    ax.set_yticks(np.arange(ROWS))
    cb2 = fig.colorbar(im2, ax=ax, label="z-scored petal length", pad=0.06)

    fig.tight_layout()
    try:
        from llm_tools import check_figure
        check_figure(fig)
    except Exception as e:
        print("check_figure not available:", e)
    fig.savefig("map.png", bbox_inches="tight")
    print("wrote map.png")


if __name__ == "__main__":
    main()