#!/usr/bin/env python3
"""Self-Organizing Map (Kohonen) for iris.csv - NumPy only for the SOM itself.

Spec implemented (readings stated where the spec admits two):
  * grid: 8 rows x 5 cols = 40 nodes
  * weights initialised from random data rows: 40 DISTINCT rows sampled
    WITHOUT replacement from the 150 data rows
  * 10,000 training steps, ONE random sample per step (with replacement)
  * Gaussian neighbourhood exp(-d_grid^2 / (2*sigma^2)), sigma: 3.0 -> 0.5
  * learning rate alpha: 0.5 -> 0.01 (both decays exponential in log-space)
  * numpy.random.default_rng(20261211) for every random draw
  * z-score uses the population std (ddof=0)
  * a plain-Python-loop reference implementation is checked to agree
    BIT-FOR-BIT on the first 250 steps (same init weights, same sample order)

Outputs: node_assignments.csv, som_weights.csv, som_plots.png (+ preview).
"""

import csv
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

SEED           = 20261211
ROWS, COLS     = 8, 5             # grid: 8 rows (y) x 5 cols (x)
STEPS          = 10_000
ALPHA0, ALPHA1 = 0.5, 0.01        # learning-rate decay (exponential)
SIGMA0, SIGMA1 = 3.0, 0.5         # neighbourhood sigma decay (exponential)
CHECK_STEPS    = 250              # steps for the vectorised-vs-reference check
IRIS_CSV       = "iris.csv"


# --------------------------------------------------------------------- data

def load_iris(path):
    """Read iris.csv (written by R's write.csv) with the stdlib csv module."""
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    header = [h.strip('"') for h in rows[0]]
    sp = header.index("Species")
    feat = [i for i in range(len(header)) if header[i] != "Species"]
    X = np.array([[float(r[i]) for i in feat] for r in rows[1:]], dtype=float)
    species = [r[sp] for r in rows[1:]]
    return [header[i] for i in feat], X, species


def zscore(X):
    """Column-wise z-score using the population std (ddof=0)."""
    return (X - X.mean(axis=0)) / X.std(axis=0)


# ---------------------------------------------------------------- schedules

def make_schedules(steps):
    """Exponential decay v(t) = v0 * (v1/v0)^(t/(steps-1)); endpoints exact."""
    frac = np.arange(steps, dtype=float) / (steps - 1)
    return ALPHA0 * (ALPHA1 / ALPHA0) ** frac, SIGMA0 * (SIGMA1 / SIGMA0) ** frac


# ------------------------------------------- vectorised NumPy SOM (main version)

def train_som(W0, X, sample_idx, alpha, sigma):
    """Vectorised SOM. Returns (trained weights, flat BMU index per step).

    Per-element arithmetic is performed in the SAME order as the reference
    implementation below so the two agree bit-for-bit.
    """
    rows, cols, p = W0.shape
    ii, jj = np.indices((rows, cols))
    W = W0.copy()
    bmus = np.empty(len(sample_idx), dtype=np.int64)
    for t in range(len(sample_idx)):
        x = X[sample_idx[t]]
        a = alpha[t]
        s2 = 2.0 * sigma[t] * sigma[t]
        diff = W - x                                     # (rows, cols, p)
        d2 = (diff[:, :, 0] * diff[:, :, 0]
              + diff[:, :, 1] * diff[:, :, 1]
              + diff[:, :, 2] * diff[:, :, 2]
              + diff[:, :, 3] * diff[:, :, 3])           # p == 4, left-to-right
        bmu = int(np.argmin(d2))                         # first minimum on ties
        bmus[t] = bmu
        bi, bj = np.unravel_index(bmu, (rows, cols))
        h = np.exp(-((ii - bi) * (ii - bi) + (jj - bj) * (jj - bj)) / s2)
        W += (a * h)[:, :, None] * (x - W)               # simultaneous update
    return W, bmus


# --------------------------------------------- reference version (plain loops)

def train_som_reference(W0, X, sample_idx, alpha, sigma, n_steps):
    """Obviously-correct reference: nested Python loops for BMU search and update."""
    rows, cols, p = W0.shape
    W = [[[float(W0[i, j, f]) for f in range(p)] for j in range(cols)]
         for i in range(rows)]
    bmus = []
    for t in range(n_steps):
        x = [float(X[sample_idx[t], f]) for f in range(p)]
        a = float(alpha[t])
        s2 = 2.0 * float(sigma[t]) * float(sigma[t])
        # --- BMU search: plain nested loops, strict '<' => first minimum wins
        best_d = None
        bi = bj = 0
        for i in range(rows):
            for j in range(cols):
                acc = 0.0
                for f in range(p):
                    d = W[i][j][f] - x[f]
                    acc += d * d
                if best_d is None or acc < best_d:
                    best_d = acc
                    bi, bj = i, j
        bmus.append(bi * cols + bj)
        # --- update: plain nested loops over the whole grid
        for i in range(rows):
            for j in range(cols):
                di = i - bi
                dj = j - bj
                h = float(np.exp(-((di * di) + (dj * dj)) / s2))
                coef = a * h
                for f in range(p):
                    W[i][j][f] += coef * (x[f] - W[i][j][f])
    return np.array(W), bmus


# ------------------------------------------------------------------ metrics

def compute_metrics(W, X, species):
    rows, cols, p = W.shape
    n = X.shape[0]
    d2 = ((X[:, None, None, :] - W[None, :, :, :]) ** 2).sum(axis=-1)  # (n, nodes)
    flat = d2.reshape(n, rows * cols)
    order = np.argsort(flat, axis=1, kind="stable")
    b1, b2 = order[:, 0], order[:, 1]
    dist1 = np.sqrt(flat[np.arange(n), b1])
    r1, c1 = np.unravel_index(b1, (rows, cols))
    r2, c2 = np.unravel_index(b2, (rows, cols))
    cheb = np.maximum(np.abs(r1 - r2), np.abs(c1 - c2))
    topo = float((cheb > 1).mean())       # 1st & 2nd BMU not 8-adjacent => error
    used = int(len(np.unique(b1)))
    sp = np.asarray(species)
    majority = 0
    for node in range(rows * cols):
        m = b1 == node
        if m.any():
            _, cnt = np.unique(sp[m], return_counts=True)
            majority += int(cnt.max())
    purity = majority / n
    return dict(q_mean=float(dist1.mean()), q_sq=float((dist1 ** 2).mean()),
                topo=topo, used=used, purity=purity, bmu=b1, bmu_rc=(r1, c1),
                dist=dist1)


def umatrix(W):
    """Mean Euclidean distance between each node and its (up to 4) orthogonal neighbours."""
    rows, cols, p = W.shape
    U = np.zeros((rows, cols))
    for i in range(rows):
        for j in range(cols):
            ds = []
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                a, b = i + di, j + dj
                if 0 <= a < rows and 0 <= b < cols:
                    v = W[i, j] - W[a, b]
                    ds.append(float(np.sqrt((v * v).sum())))
            U[i, j] = float(np.mean(ds))
    return U


# -------------------------------------------------------------------- CSVs

def write_csvs(feats, species, M, W):
    rows, cols, p = W.shape
    n = len(species)
    r1, c1 = M["bmu_rc"]
    cols_a = ["sample_index", "species", "bmu_row", "bmu_col", "node_id",
              "euclid_dist_to_bmu"]
    with open("node_assignments.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols_a)
        for i in range(n):
            w.writerow([i, species[i], int(r1[i]), int(c1[i]), int(M["bmu"][i]),
                        f"{M['dist'][i]:.6f}"])
    print("node_assignments.csv columns:", cols_a)
    cols_w = ["node_id", "grid_row", "grid_col"] + list(feats)
    with open("som_weights.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols_w)
        for i in range(rows):
            for j in range(cols):
                w.writerow([i * cols + j, i, j] + [f"{v:.6f}" for v in W[i, j]])
    print("som_weights.csv columns:", cols_w)


# ------------------------------------------------------------------ plots

def make_plots(W, feats, species, U, comp_col, M, png):
    rows, cols, p = W.shape
    n = len(species)
    rng_plot = np.random.default_rng(SEED + 1)          # separate, reproducible jitter
    jx = rng_plot.uniform(-0.25, 0.25, n)
    jy = rng_plot.uniform(-0.25, 0.25, n)
    r1, c1 = M["bmu_rc"]
    species_list = sorted(set(species))
    markers = ["o", "s", "^", "D", "v", "P", "X", "h"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
              "#8c564b", "#e377c2", "#7f7f7f"]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.7))

    # Panel 1: U-matrix (all 4 features folded into one distance)
    ax = axes[0]
    im0 = ax.imshow(U, origin="upper", cmap="viridis")
    ax.set_title("U-matrix (mean distance to\nup to 4 orthogonal neighbours)")
    ax.set_xticks(range(cols)); ax.set_yticks(range(rows))
    ax.set_xlabel("grid col (0-4)"); ax.set_ylabel("grid row (0-7)")
    fig.colorbar(im0, ax=ax, shrink=0.85, label="U")

    # Panel 2: samples on the grid, jittered, colour AND marker per species
    ax = axes[1]
    nx = np.tile(np.arange(cols), rows)
    ny = np.repeat(np.arange(rows), cols)
    ax.scatter(nx, ny, s=10, c="0.75", marker=".", zorder=1)   # node centres
    handles = []
    for k, s in enumerate(species_list):
        m = np.asarray(species) == s
        handles.append(ax.scatter(c1[m] + jx[m], r1[m] + jy[m], s=34,
                                  c=colors[k], marker=markers[k],
                                  edgecolors="k", linewidths=0.3,
                                  label=f"{s} (n={int(m.sum())})", zorder=3))
    ax.set_xlim(-0.7, cols - 0.3)
    ax.set_ylim(-0.7, rows - 0.3)
    ax.invert_yaxis()          # row 0 at top: same orientation as imshow panels
    ax.set_xticks(range(cols)); ax.set_yticks(range(rows))
    ax.set_xlabel("grid col (0-4)"); ax.set_ylabel("grid row (0-7)")
    ax.set_title("Samples on grid\n(jittered, colour + marker per species)")
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               frameon=False, bbox_to_anchor=(0.5, -0.02))

    # Panel 3: one component plane
    ax = axes[2]
    im2 = ax.imshow(W[:, :, comp_col], origin="upper", cmap="viridis")
    ax.set_title(f"Component plane: {feats[comp_col]}\n(column index {comp_col})")
    ax.set_xticks(range(cols)); ax.set_yticks(range(rows))
    ax.set_xlabel("grid col (0-4)"); ax.set_ylabel("grid row (0-7)")
    fig.colorbar(im2, ax=ax, shrink=0.85, label=f"{feats[comp_col]} (z-scored)")

    fig.suptitle("Iris SOM - 8x5 grid, 10,000 steps, seed 20261211")
    plt.tight_layout(rect=[0, 0.10, 1, 0.94])
    fig.savefig(png, dpi=150)
    print(f"saved {png}")
    im = Image.open(png)
    im.thumbnail((600, 600))
    im.save("som_plots_preview.png")
    print("saved som_plots_preview.png (width<=600 px for viewing)")


# -------------------------------------------------------------------- main

def main():
    feats, X_raw, species = load_iris(IRIS_CSV)
    print(f"iris.csv: {X_raw.shape[0]} samples, {len(feats)} features: {feats}")
    print("species counts:", {s: species.count(s) for s in sorted(set(species))})
    X = zscore(X_raw)   # population std, ddof=0

    rng = np.random.default_rng(SEED)
    init_rows = rng.choice(X.shape[0], size=ROWS * COLS, replace=False)
    W0 = X[init_rows].reshape(ROWS, COLS, len(feats))
    sample_idx = rng.integers(0, X.shape[0], size=STEPS)
    alpha, sigma = make_schedules(STEPS)
    print(f"init: 40 distinct random data rows (without replacement)")
    print(f"schedules: alpha {alpha[0]:.3f} -> {alpha[-1]:.4f}, "
          f"sigma {sigma[0]:.2f} -> {sigma[-1]:.2f} (exponential)")

    # --- reference check: first CHECK_STEPS steps, same init & sample order
    Wc_vec, bmus_vec = train_som(W0, X, sample_idx[:CHECK_STEPS],
                                 alpha[:CHECK_STEPS], sigma[:CHECK_STEPS])
    Wc_ref, bmus_ref = train_som_reference(W0, X, sample_idx[:CHECK_STEPS],
                                           alpha[:CHECK_STEPS], sigma[:CHECK_STEPS],
                                           CHECK_STEPS)
    bitwise = bool(np.array_equal(Wc_vec, Wc_ref))
    maxdiff = float(np.max(np.abs(Wc_vec - Wc_ref)))
    same_bmus = bool(np.array_equal(bmus_vec, np.asarray(bmus_ref)))
    print(f"reference check ({CHECK_STEPS} steps, same start & sample order):")
    print(f"  weights bitwise identical: {bitwise} (max |diff| = {maxdiff})")
    print(f"  BMU sequence identical:    {same_bmus} ({CHECK_STEPS}/{CHECK_STEPS} steps)")
    assert bitwise and same_bmus, "vectorised and reference implementations disagree"

    # --- full training (deterministic => identical to the reference for ALL steps)
    t0 = time.time()
    W, _ = train_som(W0, X, sample_idx, alpha, sigma)
    print(f"trained {STEPS} steps in {time.time() - t0:.2f} s")

    M = compute_metrics(W, X, species)
    print("metrics:")
    print(f"  quantisation error: mean Euclidean dist to BMU = {M['q_mean']:.4f}"
          f"  (mean squared = {M['q_sq']:.4f})")
    print(f"  topographic error (8-neighbourhood) = {M['topo']:.4f}")
    print(f"  nodes used: {M['used']}/{ROWS * COLS}")
    print(f"  purity (sum of per-node majority counts / {len(species)}) = {M['purity']:.4f}")

    write_csvs(feats, species, M, W)

    U = umatrix(W)
    comp_col = 2
    print(f"component plane plotted: column index {comp_col} = '{feats[comp_col]}'")
    print("grid orientation in ALL panels: row 0 at top, col 0 at left;"
          " x ticks 0..4, y ticks 0..7")
    make_plots(W, feats, species, U, comp_col, M, "som_plots.png")


if __name__ == "__main__":
    main()
