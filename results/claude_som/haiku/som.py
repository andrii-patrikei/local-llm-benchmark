#!/usr/bin/env python3
"""Self-Organizing Map on iris (z-scored features). NumPy does the SOM math."""
import csv
import math
import os
import time
from collections import Counter

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "."  # original run used its own work folder
SEED = 42
ROWS, COLS = 8, 5
N_STEPS = 10000
ALPHA0, ALPHA1 = 0.5, 0.01
SIGMA0, SIGMA1 = 3.0, 0.5
N_CHECK = 5  # steps compared one by one between reference and fast versions
MARKERS = {"setosa": "o", "versicolor": "s", "virginica": "^"}
COLORS = {"setosa": "tab:blue", "versicolor": "tab:orange", "virginica": "tab:green"}

GR, GC = np.meshgrid(np.arange(ROWS), np.arange(COLS), indexing="ij")  # (8, 5)


def load_iris(path):
    with open(path, newline="") as f:
        rdr = csv.reader(f)
        header = next(rdr)
        rows = list(rdr)
    feats = header[:4]
    X = np.array([[float(v) for v in r[:4]] for r in rows], dtype=float)
    species = np.array([r[4] for r in rows])
    return X, species, feats


def zscore(X):
    # population std (ddof=0), numpy default
    return (X - X.mean(axis=0)) / X.std(axis=0)


def schedule(t):
    # exponential decay over the whole run: value at t=0 is start, at t=N_STEPS-1 is end
    frac = t / (N_STEPS - 1)
    alpha = ALPHA0 * (ALPHA1 / ALPHA0) ** frac
    sigma = SIGMA0 * (SIGMA1 / SIGMA0) ** frac
    return alpha, sigma


# ---------- fast (NumPy) version ----------
def bmu_fast(W, x):
    d2 = ((W - x) ** 2).sum(axis=2)  # (8, 5)
    r, c = np.unravel_index(np.argmin(d2), d2.shape)
    return int(r), int(c)


def step_fast(W, x, alpha, sigma):
    r, c = bmu_fast(W, x)
    d2g = (GR - r) ** 2 + (GC - c) ** 2
    h = np.exp(-d2g / (2 * sigma ** 2))  # (8, 5)
    W += alpha * h[:, :, None] * (x - W)
    return r, c


# ---------- reference (plain Python loops) ----------
def bmu_ref(W, x):
    best, br, bc = None, 0, 0
    for r in range(ROWS):
        for c in range(COLS):
            s = 0.0
            for k in range(4):
                diff = W[r][c][k] - x[k]
                s += diff * diff
            if best is None or s < best:
                best, br, bc = s, r, c
    return br, bc


def step_ref(W, x, alpha, sigma):
    br, bc = bmu_ref(W, x)
    for r in range(ROWS):
        for c in range(COLS):
            d2 = (r - br) ** 2 + (c - bc) ** 2
            h = math.exp(-d2 / (2 * sigma ** 2))
            for k in range(4):
                W[r][c][k] += alpha * h * (x[k] - W[r][c][k])
    return br, bc


def compare_first_steps(W0, X, order, n):
    Wf = W0.copy()
    Wr = W0.tolist()
    for t in range(n):
        a, s = schedule(t)
        bf = step_fast(Wf, X[order[t]], a, s)
        br = step_ref(Wr, X[order[t]].tolist(), a, s)
        diff = np.abs(Wf - np.array(Wr)).max()
        print(f"  step {t}: bmu fast={bf} ref={br} max|dW|={diff:.2e}")
        assert bf == br and diff < 1e-12
    print("  first steps: identical BMU and weights")


def tiny_check():
    # known example: all nodes at 10, node (3,2) at 0, sample at 2
    W = np.full((ROWS, COLS, 4), 10.0)
    W[3, 2, :] = 0.0
    assert bmu_fast(W, np.zeros(4)) == (3, 2)
    assert bmu_ref(W.tolist(), [0.0] * 4) == (3, 2)
    Wc = W.copy()
    step_fast(Wc, np.full(4, 2.0), 0.5, 1.0)
    assert np.allclose(Wc[3, 2], 1.0)                             # 0 + 0.5*(2-0)
    assert np.allclose(Wc[3, 3], 10 + 0.5 * math.exp(-0.5) * (2 - 10))
    # node (0,0): d2 = 3^2 + 2^2 = 13, so h = exp(-13 / 2)
    assert np.allclose(Wc[0, 0], 10 + 0.5 * math.exp(-6.5) * (2 - 10))
    print("  tiny known example: passed")


def train_fast(W0, X, order, n_steps):
    W = W0.copy()
    bmus = []
    for t in range(n_steps):
        a, s = schedule(t)
        bmus.append(step_fast(W, X[order[t]], a, s))
    return W, bmus


def train_ref(W0, X, order, n_steps):
    W = W0.tolist()
    bmus = []
    for t in range(n_steps):
        a, s = schedule(t)
        bmus.append(step_ref(W, X[order[t]].tolist(), a, s))
    return np.array(W), bmus


# ---------- metrics ----------
def quant_error(W, X):
    flat = W.reshape(-1, 4)  # (40, 4)
    d = np.sqrt(((X[:, None, :] - flat[None, :, :]) ** 2).sum(axis=2))  # (150, 40)
    return d.min(axis=1).mean()


def topo_error(W, X):
    flat = W.reshape(-1, 4)
    d2 = ((X[:, None, :] - flat[None, :, :]) ** 2).sum(axis=2)  # (150, 40)
    order = np.argsort(d2, axis=1)
    r1, c1 = np.divmod(order[:, 0], COLS)
    r2, c2 = np.divmod(order[:, 1], COLS)
    adjacent = np.maximum(np.abs(r1 - r2), np.abs(c1 - c2)) == 1  # 8-neighbourhood
    return 1.0 - adjacent.mean()


def umatrix(W):
    U = np.zeros((ROWS, COLS))
    for r in range(ROWS):
        for c in range(COLS):
            ds = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < ROWS and 0 <= cc < COLS:
                        ds.append(np.linalg.norm(W[r, c] - W[rr, cc]))
            U[r, c] = np.mean(ds)
    return U


def setup_axes(ax, title):
    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    ax.set_xlim(-0.5, COLS - 0.5)
    ax.set_ylim(ROWS - 0.5, -0.5)  # row 0 at top, same as origin="upper"
    ax.set_xlabel("grid column")
    ax.set_ylabel("grid row")
    ax.set_title(title, fontsize=10)


def main():
    t0 = time.time()
    os.chdir(OUT)
    X_raw, species, feats = load_iris(os.path.join(OUT, "iris.csv"))
    print("raw X shape:", X_raw.shape, "features:", feats)
    X = zscore(X_raw)
    print("z-scored means:", np.round(X.mean(axis=0), 10), "stds:", np.round(X.std(axis=0), 6))
    N = X.shape[0]

    rng = np.random.default_rng(SEED)
    init_idx = rng.choice(N, size=ROWS * COLS, replace=False)
    W0 = X[init_idx].reshape(ROWS, COLS, 4)
    order = rng.integers(0, N, size=N_STEPS)
    print("W0 shape:", W0.shape, "order shape:", order.shape)

    print("tiny check:")
    tiny_check()
    print(f"reference check, first {N_CHECK} steps:")
    compare_first_steps(W0, X, order, N_CHECK)

    print(f"full run: fast vs reference, {N_STEPS} steps")
    Wf, bf = train_fast(W0, X, order, N_STEPS)
    Wr, br = train_ref(W0, X, order, N_STEPS)
    same = sum(a == b for a, b in zip(bf, br))
    print(f"  final W shapes fast={Wf.shape} ref={Wr.shape}; max|dW|={np.abs(Wf - Wr).max():.2e}")
    print(f"  BMUs identical at {same}/{N_STEPS} steps")
    assert np.allclose(Wf, Wr, atol=1e-9) and same == N_STEPS
    W = Wf

    qe = quant_error(W, X)
    te = topo_error(W, X)
    bmu = np.array([bmu_fast(W, X[i]) for i in range(N)])  # (150, 2)
    node_id = bmu[:, 0] * COLS + bmu[:, 1]
    used = len(np.unique(node_id))
    majority = 0
    for node in np.unique(node_id):
        members = species[node_id == node]
        majority += Counter(members).most_common(1)[0][1]
    purity = majority / N
    print(f"quantisation error: {qe:.4f}")
    print(f"topographic error (8 neighbours): {te:.4f}")
    print(f"nodes used: {used} of {ROWS * COLS}")
    print(f"purity vs species: {purity:.4f}")

    # save CSVs with the csv module
    with open(os.path.join(OUT, "node_assignments.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_index", "species", "bmu_row", "bmu_col", "node_id"])
        for i in range(N):
            w.writerow([i, species[i], bmu[i, 0], bmu[i, 1], node_id[i]])
    with open(os.path.join(OUT, "som_weights.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node_id", "row", "col"] + feats)
        for r in range(ROWS):
            for c in range(COLS):
                w.writerow([r * COLS + c, r, c] + [float(v) for v in W[r, c]])
    with open(os.path.join(OUT, "node_assignments.csv")) as f:
        print("node_assignments.csv rows:", sum(1 for _ in f) - 1)
    with open(os.path.join(OUT, "som_weights.csv")) as f:
        hdr = next(csv.reader(f))
        print("som_weights.csv columns:", hdr)
        print("som_weights.csv rows:", sum(1 for _ in f))

    # plots
    U = umatrix(W)
    print("U-matrix shape:", U.shape, "min/max:", round(U.min(), 3), round(U.max(), 3))

    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=100)
    im = ax.imshow(U, cmap="viridis", origin="upper", aspect="equal")
    setup_axes(ax, "U-matrix (mean distance to 8 neighbours, 4 features)")
    fig.colorbar(im, ax=ax, label="distance")
    fig.savefig(os.path.join(OUT, "som_umatrix.png"), bbox_inches="tight")
    plt.close(fig)

    jrng = np.random.default_rng(SEED + 1)
    jx = jrng.uniform(-0.3, 0.3, N)
    jy = jrng.uniform(-0.3, 0.3, N)
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=100)
    ax.imshow(U, cmap="Greys", origin="upper", aspect="equal", alpha=0.25)
    for sp in MARKERS:
        m = species == sp
        ax.scatter(bmu[m, 1] + jx[m], bmu[m, 0] + jy[m], c=COLORS[sp], marker=MARKERS[sp],
                   edgecolors="k", s=36, alpha=0.85, label=sp)
    setup_axes(ax, "Iris samples on SOM grid (jittered, colour and marker = species)")
    ax.legend(title="species", loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.savefig(os.path.join(OUT, "som_samples_grid.png"), bbox_inches="tight")
    plt.close(fig)

    k = feats.index("Petal.Length")
    print("component plane column:", feats[k])
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=100)
    im = ax.imshow(W[:, :, k], cmap="viridis", origin="upper", aspect="equal")
    setup_axes(ax, f"Component plane: {feats[k]} (z-scored weights)")
    fig.colorbar(im, ax=ax, label=feats[k])
    fig.savefig(os.path.join(OUT, "som_component_petal_length.png"), bbox_inches="tight")
    plt.close(fig)

    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
