import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure

ROWS, COLS = 8, 5

def load_weights():
    w = np.zeros((40, 4))
    with open("weights.csv", newline="") as f:
        for r in csv.DictReader(f):
            k = int(r["node"])
            w[k] = [float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])]
    return w.reshape(ROWS, COLS, 4)

def load_nodes():
    nodes = np.zeros(150, dtype=int)
    with open("nodes.csv", newline="") as f:
        for r in csv.DictReader(f):
            nodes[int(r["flower"])] = int(r["node"])
    return nodes

def load_species():
    species = []
    with open("iris.csv", newline="") as f:
        for r in csv.DictReader(f):
            species.append(r["Species"].strip('"').strip())
    return species

def main():
    W = load_weights()  # (row, col, 4)
    nodes = load_nodes()
    species_list = load_species()

    # U-matrix
    U = np.zeros((ROWS, COLS))
    for r in range(ROWS):
        for c in range(COLS):
            dists = []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < ROWS and 0 <= nc < COLS:
                    dists.append(np.linalg.norm(W[r, c] - W[nr, nc]))
            U[r, c] = np.mean(dists) if dists else 0.0

    # Component plane: petal length = w3 (index 2)
    comp = W[:, :, 2]

    fig, axes = plt.subplots(1, 3, figsize=(11, 5), gridspec_kw={"width_ratios": [1, 1, 1]})

    # Panel 1: U-matrix
    im0 = axes[0].imshow(U, origin="upper", aspect="equal", cmap="viridis")
    axes[0].set_title("U-matrix")
    axes[0].set_xlabel("column")
    axes[0].set_ylabel("row")
    axes[0].set_xticks(np.arange(COLS))
    axes[0].set_yticks(np.arange(ROWS))
    axes[0].set_xlim(-0.5, COLS - 0.5)
    axes[0].set_ylim(ROWS - 0.5, -0.5)
    fig.colorbar(im0, ax=axes[0], label="mean neighbour distance")

    # Panel 2: flowers on map
    # Deterministic 3x3 grid offsets within each cell (max 9 flowers per node),
    # so no point hides another.
    offsets = np.zeros((150, 2))
    by_node = {}
    for i, nd in enumerate(nodes):
        by_node.setdefault(int(nd), []).append(i)
    for nd, members in by_node.items():
        for j, i in enumerate(sorted(members)):
            offsets[i, 0] = ((j % 3) - 1) * 0.30
            offsets[i, 1] = (((j // 3) % 3) - 1) * 0.30
    style = {
        "setosa": {"color": "#1f77b4", "marker": "o"},
        "versicolor": {"color": "#ff7f0e", "marker": "^"},
        "virginica": {"color": "#2ca02c", "marker": "s"},
    }
    # fallback for unexpected names
    for sp in sorted(set(species_list)):
        if sp not in style:
            style[sp] = {"color": "#9467bd", "marker": "D"}
    for sp in sorted(set(species_list)):
        xs, ys = [], []
        for i, sp_i in enumerate(species_list):
            if sp_i == sp:
                r, c = divmod(int(nodes[i]), COLS)
                xs.append(c + offsets[i, 0])
                ys.append(r + offsets[i, 1])
        axes[1].scatter(xs, ys, s=28, color=style[sp]["color"],
                        marker=style[sp]["marker"], edgecolors="white", linewidths=0.5,
                        label=sp)
    axes[1].set_title("Flowers on map")
    axes[1].set_xlabel("column")
    axes[1].set_ylabel("row")
    axes[1].set_xticks(np.arange(COLS))
    axes[1].set_yticks(np.arange(ROWS))
    axes[1].set_xlim(-0.5, COLS - 0.5)
    axes[1].set_ylim(ROWS - 0.5, -0.5)
    # grid lines at cell boundaries
    for v in np.arange(COLS + 1) - 0.5:
        axes[1].axvline(v, color="gray", linewidth=0.5, alpha=0.5)
    for v in np.arange(ROWS + 1) - 0.5:
        axes[1].axhline(v, color="gray", linewidth=0.5, alpha=0.5)
    # legend outside the data
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), title="Species")

    # Panel 3: component plane petal length
    im2 = axes[2].imshow(comp, origin="upper", aspect="equal", cmap="viridis")
    axes[2].set_title("Petal length (w3)")
    axes[2].set_xlabel("column")
    axes[2].set_ylabel("row")
    axes[2].set_xticks(np.arange(COLS))
    axes[2].set_yticks(np.arange(ROWS))
    axes[2].set_xlim(-0.5, COLS - 0.5)
    axes[2].set_ylim(ROWS - 0.5, -0.5)
    fig.colorbar(im2, ax=axes[2], label="petal length (z-scored)")

    fig.tight_layout()
    check_figure(fig)
    fig.savefig("map.png", dpi=100)
    plt.close(fig)

if __name__ == "__main__":
    main()
