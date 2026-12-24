import csv
import numpy as np
import matplotlib.pyplot as plt
from llm_tools import check_figure, grid_imshow, jitter_in_cells

NROWS, NCOLS = 8, 5

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

def main():
    weights_rows = read_csv("weights.csv")
    weights_rows.sort(key=lambda r: int(r["node"]))
    assert len(weights_rows) == 40
    # W[node, dim] in node order; then reshape to (row, col, dim) row-major.
    W = np.array([[float(r[f"w{d}"]) for d in range(1, 5)] for r in weights_rows])
    grid = W.reshape(NROWS, NCOLS, 4)  # grid[row, col, dim]

    nodes_rows = read_csv("nodes.csv")
    nodes_rows.sort(key=lambda r: int(r["flower"]))
    assert len(nodes_rows) == 150
    node_of = np.array([int(r["node"]) for r in nodes_rows])
    iris_rows = read_csv("iris.csv")
    assert len(iris_rows) == 150
    species = [r["Species"] for r in iris_rows]

    # U-matrix: mean distance to up/down/left/right neighbours.
    U = np.zeros((NROWS, NCOLS))
    for r in range(NROWS):
        for c in range(NCOLS):
            dists = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < NROWS and 0 <= cc < NCOLS:
                    dists.append(np.linalg.norm(grid[r, c] - grid[rr, cc]))
            U[r, c] = np.mean(dists)

    petal = grid[:, :, 2]  # w3 = petal length

    rng = np.random.default_rng(42)
    cells = np.column_stack([np.array([int(n) % NCOLS for n in node_of]),
                             np.array([int(n) // NCOLS for n in node_of])])
    points = jitter_in_cells(cells, rng)

    style = {
        "setosa":    ("#1f77b4", "o"),
        "versicolor": ("#ff7f0e", "s"),
        "virginica":  ("#2ca02c", "^"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(10, 7))
    for ax in axes:
        ax.set_xlim(-0.5, NCOLS - 0.5)
        ax.set_ylim(-0.5, NROWS - 0.5)
        ax.set_xticks(range(NCOLS))
        ax.set_yticks(range(NROWS))
        ax.set_xlabel("column")
        ax.set_ylabel("row")
        ax.set_aspect("equal")

    grid_imshow(axes[0], U, origin="lower")
    axes[0].set_title("U-matrix")
    cb0 = fig.colorbar(axes[0].images[0], ax=axes[0])
    cb0.set_label("mean distance to neighbours")

    for sp in ["setosa", "versicolor", "virginica"]:
        mask = np.array([s == sp for s in species])
        axes[1].scatter(points[mask, 0], points[mask, 1],
                        color=style[sp][0], marker=style[sp][1],
                        s=45, edgecolors="white", linewidths=0.5, label=sp)
    axes[1].set_title("Flowers on the map")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.28))

    grid_imshow(axes[2], petal, origin="lower")
    axes[2].set_title("Petal length (w3)")
    cb2 = fig.colorbar(axes[2].images[0], ax=axes[2])
    cb2.set_label("w3")

    fig.suptitle("Self-organizing map (8 x 5)")
    fig.subplots_adjust(left=0.07, right=0.92, top=0.88, bottom=0.22, wspace=0.45)
    problems = check_figure(fig)
    print("check_figure:", problems)
    fig.savefig("map.png", dpi=100)
    print("wrote map.png")

if __name__ == "__main__":
    main()
