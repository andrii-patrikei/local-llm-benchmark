"""Self-Organizing Map on iris.csv — NumPy only.

Grid: 8 rows x 5 cols. Gaussian neighbourhood, geometric decay of
alpha (0.5 -> 0.01) and sigma (3.0 -> 0.5) over 10000 steps, one random
sample per step, np.random.default_rng(seed).

Includes a plain-loop reference implementation of BMU search + update;
both are compared over the first few steps (same init, same sample order).
"""
import csv
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from llm_tools import check_figure, grid_imshow, jitter_in_cells

SEED = 42
GRID_R, GRID_C = 8, 5
STEPS = 10_000
FEATURES = ["Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width"]

# ---------------------------------------------------------------- data
def load_iris(path="iris.csv"):
    X, y = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            X.append([float(row[c]) for c in FEATURES])
            y.append(row["Species"])
    X = np.array(X)
    y = np.array(y)
    Xz = (X - X.mean(axis=0)) / X.std(axis=0)   # z-score, ddof=0
    return X, Xz, y

# ------------------------------------------------------- schedule
def schedule(t, steps):
    """alpha 0.5 -> 0.01, sigma 3.0 -> 0.5, geometric, t in 0..steps-1."""
    frac = t / (steps - 1)
    alpha = 0.5 * (0.01 / 0.5) ** frac
    sigma = 3.0 * (0.5 / 3.0) ** frac
    return alpha, sigma

# ------------------------------------------------- fast (NumPy) SOM
def som_fast(X, W0, sample_idx, steps):
    """Vectorised: update ALL nodes with h = exp(-d2/(2 sigma^2))."""
    W = W0.copy()
    r = np.repeat(np.arange(GRID_R), GRID_C).astype(float)   # row of each node
    c = np.tile(np.arange(GRID_C), GRID_R).astype(float)     # col of each node
    bmus = np.empty(len(sample_idx), dtype=int)
    for t in range(steps):
        alpha, sigma = schedule(t, steps)
        x = X[sample_idx[t]]
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))                # first minimum on ties
        bmus[t] = bmu
        dr = r - bmu // GRID_C                  # squared grid distance to BMU
        dc = c - bmu % GRID_C
        h = np.exp(-(dr ** 2 + dc ** 2) / (2.0 * sigma ** 2))
        W += alpha * h[:, None] * (x - W)
    return W, bmus

# ------------------------------------------ reference (plain loops)
def som_reference(X, W0, sample_idx, steps):
    """Obviously-correct plain-Python version: list weights, explicit loops."""
    n, p = len(X), len(X[0])
    W = [[float(v) for v in row] for row in W0]
    coords = [(i, j) for i in range(GRID_R) for j in range(GRID_C)]
    bmus = []
    for t in range(steps):
        alpha, sigma = schedule(t, steps)
        x = [float(v) for v in X[sample_idx[t]]]
        # BMU search: strict < keeps the FIRST minimum
        bmu, best = 0, math.inf
        for k in range(len(coords)):
            d = 0.0
            for f in range(p):
                d += (W[k][f] - x[f]) ** 2
            if d < best:
                best, bmu = d, k
        bmus.append(bmu)
        # update every node with Gaussian neighbourhood
        two_s2 = 2.0 * sigma * sigma
        for k, (ri, cj) in enumerate(coords):
            bi, bj = coords[bmu]
            h = math.exp(-((ri - bi) ** 2 + (cj - bj) ** 2) / two_s2)
            for f in range(p):
                W[k][f] += alpha * h * (x[f] - W[k][f])
    return np.array(W), np.array(bmus, dtype=int)

# ------------------------------------------------------------ metrics
def bmu_and_dist(X, W):
    d2 = ((X[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)   # (n, 40)
    return d2

def quantisation_error(d2):
    return float(np.sqrt(d2.min(axis=1)).mean())

def topographic_error(d2):
    """Fraction of samples whose 1st and 2nd BMU are NOT 8-adjacent."""
    order = np.argsort(d2, axis=1)
    b1, b2 = order[:, 0], order[:, 1]
    r1, c1 = np.divmod(b1, GRID_C)
    r2, c2 = np.divmod(b2, GRID_C)
    adjacent = (np.abs(r1 - r2) <= 1) & (np.abs(c1 - c2) <= 1)
    return float((~adjacent).mean())

def purity(d2, y):
    """Sample-weighted majority purity over all 40 nodes."""
    assign = np.argmin(d2, axis=1)
    total_correct = 0
    for node in range(GRID_R * GRID_C):
        mask = assign == node
        if not mask.any():
            continue
        counts = np.bincount(np.unique(y[mask], return_inverse=True)[1])
        total_correct += counts.max()
    return float(total_correct / len(y)), assign

# ---------------------------------------------------------------- main
def main():
    X, Xz, y = load_iris()
    n, p = Xz.shape
    rng = np.random.default_rng(SEED)
    init_rows = rng.integers(0, n, size=GRID_R * GRID_C)      # random data rows
    sample_idx = rng.integers(0, n, size=STEPS)               # one sample per step
    W0 = Xz[init_rows]

    # ---- Step 4: reference check on a few steps (same init, same order)
    K = 5
    Wf, bf = som_fast(Xz, W0, sample_idx[:K], K)
    Wr, br = som_reference(Xz, W0, sample_idx[:K], K)
    max_diff = float(np.abs(Wf - Wr).max())
    print(f"reference check ({K} steps): BMUs identical = {np.array_equal(bf, br)}, "
          f"max |W_fast - W_ref| = {max_diff:.3e}")
    assert np.array_equal(bf, br) and max_diff < 1e-9, "fast vs reference mismatch"

    # ---- full training (fast version; before/after QE proves it learned)
    d2_init = bmu_and_dist(Xz, W0)
    print(f"quantisation error BEFORE training (random init): {quantisation_error(d2_init):.4f}")
    W, bmus = som_fast(Xz, W0, sample_idx, STEPS)
    d2 = bmu_and_dist(Xz, W)
    assign = np.argmin(d2, axis=1)

    qe = quantisation_error(d2)
    te = topographic_error(d2)
    nodes_used = len(np.unique(assign))
    pur, assign = purity(d2, y)
    print(f"quantisation error AFTER training:  {qe:.4f}")
    print(f"topographic error (8-neighbours):   {te:.4f}")
    print(f"nodes used: {nodes_used} / {GRID_R * GRID_C}")
    print(f"purity (sample-weighted majority):  {pur:.4f}")

    # ---- CSVs
    with open("node_assignments.csv", "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["sample_index"] + FEATURES + ["Species",
                        "bmu_node", "bmu_row", "bmu_col", "distance_to_bmu"])
        for i in range(n):
            wcsv.writerow([i] + [round(v, 4) for v in Xz[i]] + [y[i],
                            int(assign[i]), int(assign[i] // GRID_C),
                            int(assign[i] % GRID_C),
                            round(float(np.sqrt(d2[i, assign[i]])), 4)])
    with open("som_weights.csv", "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["node_index", "node_row", "node_col"] + FEATURES)
        for k in range(GRID_R * GRID_C):
            wcsv.writerow([k, k // GRID_C, k % GRID_C] +
                          [round(float(v), 4) for v in W[k]])
    with open("node_assignments.csv") as f:
        print("node_assignments.csv columns:", f.readline().strip())
    with open("som_weights.csv") as f:
        print("som_weights.csv columns:    ", f.readline().strip())

    # ---- plots ------------------------------------------------------
    # U-matrix: mean Euclidean distance from each node to its 8-neighbours
    U = np.zeros((GRID_R, GRID_C))
    for ri in range(GRID_R):
        for cj in range(GRID_C):
            ds = []
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    ni, nj = ri + di, cj + dj
                    if 0 <= ni < GRID_R and 0 <= nj < GRID_C and (di, dj) != (0, 0):
                        ds.append(np.linalg.norm(W[ri * GRID_C + cj] - W[ni * GRID_C + nj]))
            U[ri, cj] = np.mean(ds)

    plane_col = "Petal.Length"          # component plane we plot
    plane_idx = FEATURES.index(plane_col)
    print(f"component plane plotted: column {plane_idx} = '{plane_col}' (z-scored)")

    species = sorted(set(y))
    colors = {"setosa": "tab:red", "versicolor": "tab:green", "virginica": "tab:blue"}
    markers = {"setosa": "o", "versicolor": "^", "virginica": "s"}
    cells = np.stack([assign % GRID_C, assign // GRID_C], axis=1)   # (col, row)
    jit = jitter_in_cells(cells, np.random.default_rng(SEED + 1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
    grid_imshow(axes[0], U, origin="lower", cmap="viridis")
    axes[0].set_title("U-matrix (mean dist to 8-neighbours)")
    fig.colorbar(axes[0].images[0], ax=axes[0], label="distance")

    grid_imshow(axes[1], W[:, plane_idx].reshape(GRID_R, GRID_C),
                origin="lower", cmap="coolwarm")
    axes[1].set_title(f"Component plane: {plane_col} (z-scored)")
    fig.colorbar(axes[1].images[0], ax=axes[1], label=plane_col)

    for s in species:
        m = y == s
        axes[2].scatter(jit[m, 0], jit[m, 1], c=colors[s], marker=markers[s],
                        s=45, label=s, edgecolors="k", linewidths=0.3)
    for j in range(GRID_C):
        axes[2].axvline(j + 0.5, color="grey", lw=0.6)
    for i in range(GRID_R):
        axes[2].axhline(i + 0.5, color="grey", lw=0.6)
    axes[2].set_xlim(-0.5, GRID_C - 0.5)
    axes[2].set_ylim(-0.5, GRID_R - 0.5)
    axes[2].set_title("Samples assigned to BMU cells (jittered)")
    fig.legend(loc="outside lower center", ncols=3)

    for ax, name in zip(axes, ["col j", "row i"]):
        ax.set_xlabel("col j"); ax.set_ylabel("row i")
        ax.set_xticks(range(GRID_C)); ax.set_yticks(range(GRID_R))

    problems = check_figure(fig)
    for pr in problems:
        print("check_figure:", pr)
    fig.savefig("som_iris.png", dpi=110)
    print("saved: som_iris.png, node_assignments.csv, som_weights.csv")

if __name__ == "__main__":
    main()
