import csv, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from llm_tools import check_figure

ROWS, COLS = 8, 5

def read_weights():
    rows = []
    with open("weights.csv") as f:
        for r in csv.DictReader(f):
            rows.append((int(r["node"]), int(r["row"]), int(r["col"]),
                         float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])))
    rows.sort()
    W = np.zeros((ROWS, COLS, 4))
    for node, r, c, w1, w2, w3, w4 in rows:
        W[r, c] = [w1, w2, w3, w4]
    return W

def read_nodes():
    with open("nodes.csv") as f:
        return {int(r["flower"]): int(r["node"]) for r in csv.DictReader(f)}

def read_iris():
    species = []
    with open("iris.csv") as f:
        for r in csv.DictReader(f):
            species.append(r["Species"].strip('"'))
    return species

def u_matrix(W):
    U = np.zeros((ROWS, COLS))
    for r in range(ROWS):
        for c in range(COLS):
            dists = []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < ROWS and 0 <= nc < COLS:
                    dists.append(np.linalg.norm(W[r, c] - W[nr, nc]))
            U[r, c] = float(np.mean(dists)) if dists else 0.0
    return U

def main():
    W = read_weights()
    nodes = read_nodes()
    species = read_iris()
    U = u_matrix(W)

    style = {
        "setosa":      ("#1f77b4", "o"),
        "versicolor":  ("#ff7f0e", "^"),
        "virginica":   ("#2ca02c", "s"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    fig.subplots_adjust(left=0.06, right=0.88, top=0.88, bottom=0.22, wspace=0.35)

    # Panel 1: U-matrix
    ax = axes[0]
    im = ax.imshow(U, origin="upper", extent=(-0.5, COLS - 0.5, ROWS - 0.5, -0.5),
                   aspect="equal", cmap="viridis")
    ax.set_title("U-matrix")
    ax.set_xlabel("column"); ax.set_ylabel("row")
    ax.set_xticks(range(COLS)); ax.set_yticks(range(ROWS))
    ax.set_xlim(-0.5, COLS - 0.5); ax.set_ylim(ROWS - 0.5, -0.5)
    fig.colorbar(im, ax=ax, label="mean neighbour distance")

    # Panel 2: flowers on the map
    ax = axes[1]
    ax.set_title("Flowers on the map")
    ax.set_xlabel("column"); ax.set_ylabel("row")
    ax.set_xticks(range(COLS)); ax.set_yticks(range(ROWS))
    ax.set_xlim(-0.5, COLS - 0.5); ax.set_ylim(ROWS - 0.5, -0.5)
    ax.set_aspect("equal")
    # grid background
    ax.set_xticks(np.arange(-0.5, COLS, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, ROWS, 1), minor=True)
    ax.grid(which="minor", color="lightgray", linewidth=0.7)
    # Deterministic spread inside each cell
    by_node = {}
    for flower in range(150):
        by_node.setdefault(nodes[flower], []).append(flower)
    for node, flowers in by_node.items():
        r, c = divmod(node, COLS)
        n = len(flowers)
        if n == 1:
            offs = [(0.0, 0.0)]
        else:
            g = int(math.ceil(math.sqrt(n)))
            step = 0.72 / max(1, g - 1)
            offs = []
            for idx in range(n):
                gx, gy = idx % g, idx // g
                offs.append(((gx - (g - 1) / 2) * step,
                             (gy - (g - 1) / 2) * step))
        for (flower, (dx, dy)) in zip(flowers, offs):
            color, marker = style[species[flower]]
            ax.plot(c + dx, r + dy, marker=marker, color=color,
                    markersize=7, markeredgewidth=0.8, markeredgecolor="white")
    # Legend outside the data area (below the figure)
    handles = [Line2D([], [], marker=m, color=col, markersize=8,
                      markeredgecolor="white", label=sp)
               for sp, (col, m) in style.items()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.02),
               title="Species", ncol=3, framealpha=0.95)

    # Panel 3: petal length component plane (w3)
    ax = axes[2]
    im = ax.imshow(W[:, :, 2], origin="upper",
                   extent=(-0.5, COLS - 0.5, ROWS - 0.5, -0.5),
                   aspect="equal", cmap="viridis")
    ax.set_title("Petal length (w3)")
    ax.set_xlabel("column"); ax.set_ylabel("row")
    ax.set_xticks(range(COLS)); ax.set_yticks(range(ROWS))
    ax.set_xlim(-0.5, COLS - 0.5); ax.set_ylim(ROWS - 0.5, -0.5)
    fig.colorbar(im, ax=ax, label="z-scored petal length")

    check_figure(fig)
    fig.savefig("map.png", dpi=100)

if __name__ == "__main__":
    main()
