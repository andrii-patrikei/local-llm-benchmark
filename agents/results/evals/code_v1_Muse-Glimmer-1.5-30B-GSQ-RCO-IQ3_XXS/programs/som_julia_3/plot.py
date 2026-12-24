import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS, COLS = 8, 5

def load_weights():
    w = np.zeros((ROWS, COLS, 4))
    with open("weights.csv") as f:
        r = csv.DictReader(f)
        for row in r:
            k = int(row["node"]); rr = int(row["row"]); cc = int(row["col"])
            w[rr, cc] = [float(row["w1"]), float(row["w2"]), float(row["w3"]), float(row["w4"])]
    return w

def load_nodes():
    nodes = np.zeros(150, dtype=int)
    with open("nodes.csv") as f:
        r = csv.DictReader(f)
        for row in r:
            nodes[int(row["flower"])] = int(row["node"])
    return nodes

def load_species():
    species = []
    with open("iris.csv") as f:
        r = csv.DictReader(f)
        for row in r:
            species.append(row["Species"].strip('"'))
    return species

def u_matrix(w):
    U = np.zeros((ROWS, COLS))
    for rr in range(ROWS):
        for cc in range(COLS):
            dists = []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = rr + dr, cc + dc
                if 0 <= nr < ROWS and 0 <= cc < COLS and 0 <= nc < COLS:
                    dists.append(np.linalg.norm(w[rr, cc] - w[nr, nc]))
            U[rr, cc] = np.mean(dists) if dists else 0.0
    return U

def main():
    w = load_weights()
    nodes = load_nodes()
    species = load_species()
    U = u_matrix(w)
    petal = w[:, :, 2]  # w3 = petal length

    # Deterministic per-cell sub-grid offsets so flowers in the same cell do not hide each other.
    offsets = np.zeros((150, 2))
    for k in range(40):
        idx = [i for i, n in enumerate(nodes) if n == k]
        m = len(idx)
        if m == 0:
            continue
        side = int(np.ceil(np.sqrt(m)))
        spacing = 0.8 / (side - 1) if side > 1 else 0.0
        for j, i in enumerate(idx):
            r, c = divmod(j, side)
            offsets[i, 0] = (c - (side - 1) / 2) * spacing
            offsets[i, 1] = (r - (side - 1) / 2) * spacing

    style = {
        "setosa": ("#d62728", "o"),
        "versicolor": ("#1f77b4", "s"),
        "virginica": ("#2ca02c", "^"),
    }
    # ensure all present species handled; fallback
    for sp in sorted(set(species)):
        if sp not in style:
            style[sp] = ("#9467bd", "D")

    fig, axes = plt.subplots(1, 3, figsize=(12, 5.5), dpi=100)

    # Panel 1: U-matrix
    ax = axes[0]
    im = ax.imshow(U, origin="upper", aspect="equal")
    ax.set_title("U-matrix")
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    ax.set_xticks(range(COLS)); ax.set_yticks(range(ROWS))
    ax.set_xlim(-0.5, COLS - 0.5); ax.set_ylim(ROWS - 0.5, -0.5)
    fig.colorbar(im, ax=ax, label="mean neighbour distance")

    # Panel 2: flowers on map
    ax = axes[1]
    for sp in sorted(set(species)):
        idx = [i for i, s in enumerate(species) if s == sp]
        xs = [nodes[i] % COLS + offsets[i, 0] for i in idx]
        ys = [nodes[i] // COLS + offsets[i, 1] for i in idx]
        color, marker = style[sp]
        ax.scatter(xs, ys, c=color, marker=marker, s=30, edgecolors="black", linewidths=0.3,
                   label=sp, zorder=3)
    ax.set_title("Flowers on map")
    ax.set_xlabel("col"); ax.set_ylabel("row")
    ax.set_xticks(range(COLS)); ax.set_yticks(range(ROWS))
    ax.set_xlim(-0.5, COLS - 0.5); ax.set_ylim(ROWS - 0.5, -0.5)
    ax.set_aspect("equal")
    # legend outside the data
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), title="Species")

    # Panel 3: component plane (petal length)
    ax = axes[2]
    im = ax.imshow(petal, origin="upper", aspect="equal")
    ax.set_title("Petal length")
    ax.set_xlabel("col"); ax.set_ylabel("row")
    ax.set_xticks(range(COLS)); ax.set_yticks(range(ROWS))
    ax.set_xlim(-0.5, COLS - 0.5); ax.set_ylim(ROWS - 0.5, -0.5)
    fig.colorbar(im, ax=ax, label="petal length (z-scored)")

    fig.tight_layout()
    try:
        from llm_tools import check_figure
        check_figure(fig)
    except ImportError:
        pass
    fig.savefig("map.png")
    print("wrote map.png")

if __name__ == "__main__":
    main()
