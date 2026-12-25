import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from llm_tools import check_figure

def read_weights():
    with open("weights.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["node"]))
    W = np.array([[float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])] for r in rows])
    return W

def read_nodes():
    with open("nodes.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["flower"]))
    return [int(r["node"]) for r in rows]

def read_species():
    with open("iris.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["Species"].strip('"').strip() for r in rows]

def main():
    W = read_weights()
    nodes = read_nodes()
    species = read_species()
    # grid 8 rows x 5 cols
    grid = W.reshape(8, 5, 4)  # row, col, feature

    # U-matrix: mean Euclidean distance to direct neighbours (up/down/left/right)
    U = np.zeros((8, 5))
    for r in range(8):
        for c in range(5):
            dists = []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 5:
                    dists.append(float(np.linalg.norm(grid[r, c] - grid[nr, nc])))
            U[r, c] = float(np.mean(dists)) if dists else 0.0

    petal = grid[:, :, 2]  # w3 petal length

    fig, axes = plt.subplots(1, 3, figsize=(12, 5), dpi=100)
    ax_u, ax_sc, ax_p = axes

    # Panel 1: U-matrix
    im_u = ax_u.imshow(U, origin="upper", interpolation="nearest", cmap="viridis")
    ax_u.set_title("U-matrix")
    ax_u.set_xlabel("Column")
    ax_u.set_ylabel("Row")
    ax_u.set_xticks(range(5)); ax_u.set_xticklabels(range(5))
    ax_u.set_yticks(range(8)); ax_u.set_yticklabels(range(8))
    fig.colorbar(im_u, ax=ax_u, label="Mean neighbour distance")

    # Panel 2: flowers on map
    ax_sc.set_title("Flowers on map")
    ax_sc.set_xlabel("Column")
    ax_sc.set_ylabel("Row")
    ax_sc.set_xlim(-0.5, 4.5)
    ax_sc.set_ylim(7.5, -0.5)  # row 0 at top, matching other panels
    ax_sc.set_xticks(range(5)); ax_sc.set_xticklabels(range(5))
    ax_sc.set_yticks(range(8)); ax_sc.set_yticklabels(range(8))
    # grid lines for cells
    for x in np.arange(-0.5, 5.5, 1):
        ax_sc.axvline(x, color="gray", linewidth=0.5, alpha=0.5)
    for y in np.arange(-0.5, 8.5, 1):
        ax_sc.axhline(y, color="gray", linewidth=0.5, alpha=0.5)

    # deterministic spread within cell: sub-grid per node
    from collections import defaultdict
    by_node = defaultdict(list)
    for flower, node in enumerate(nodes):
        by_node[node].append(flower)
    positions = {}
    for node, flowers in by_node.items():
        r, c = divmod(node, 5)
        m = int(np.ceil(np.sqrt(len(flowers)))) if flowers else 1
        # spacing within cell, centred
        for idx, flower in enumerate(sorted(flowers)):
            gx = idx % m
            gy = idx // m
            # offsets in (-0.35, 0.35)
            dx = ((gx - (m - 1) / 2.0) / max(m, 1)) * 0.7 if m > 1 else 0.0
            dy = ((gy - (m - 1) / 2.0) / max(m, 1)) * 0.7 if m > 1 else 0.0
            positions[flower] = (c + dx, r + dy)

    style = {
        "setosa": ("o", "#1f77b4"),
        "versicolor": ("s", "#ff7f0e"),
        "virginica": ("^", "#2ca02c"),
    }
    # fallback for unexpected species
    fallback = [("D", "#9467bd"), ("x", "#d62728"), ("*", "#8c5642")]
    fi = 0
    for sp in sorted(set(species)):
        if sp not in style:
            style[sp] = fallback[fi % len(fallback)]; fi += 1
    for sp in sorted(set(species)):
        marker, color = style[sp]
        xs = [positions[i][0] for i, s in enumerate(species) if s == sp]
        ys = [positions[i][1] for i, s in enumerate(species) if s == sp]
        ax_sc.scatter(xs, ys, marker=marker, color=color, s=45, edgecolors="white", linewidths=0.4, label=sp)
    # legend outside data
    legend_handles = []
    for sp in sorted(set(species)):
        marker, color = style[sp]
        legend_handles.append(Line2D([0], [0], marker=marker, color=color, markerfacecolor=color,
                                     markersize=8, label=sp, linestyle="None"))
    ax_sc.legend(handles=legend_handles, loc="center left", bbox_to_anchor=(1.05, 0.5), title="Species")

    # Panel 3: component plane petal length
    im_p = ax_p.imshow(petal, origin="upper", interpolation="nearest", cmap="viridis")
    ax_p.set_title("Component plane: petal length (w3)")
    ax_p.set_xlabel("Column")
    ax_p.set_ylabel("Row")
    ax_p.set_xticks(range(5)); ax_p.set_xticklabels(range(5))
    ax_p.set_yticks(range(8)); ax_p.set_yticklabels(range(8))
    fig.colorbar(im_p, ax=ax_p, label="Petal length weight")

    fig.tight_layout()
    check_figure(fig)
    fig.savefig("map.png")
    plt.close(fig)

if __name__ == "__main__":
    main()
