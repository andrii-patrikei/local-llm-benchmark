#!/usr/bin/env python
"""Self-Organizing Map (SOM) on iris. NumPy only for the SOM itself.

Spec reading (my interpretation of every unclear point):
- Grid: 8 rows x 5 cols = 40 nodes; node k <-> (row, col) = divmod(k, 5)
  (row-major flatten, row 0 first). Plots: origin="lower" (row 0 at bottom),
  identical axis numbering (row 0..7 vertical, col 0..4 horizontal) in all panels.
- Z-score: (x - mean)/std with NumPy defaults (population std, ddof=0).
- Init: 40 weights = 40 randomly drawn data rows, default_rng(42).
- Training: 10000 steps, ONE uniformly drawn sample per step;
  BMU = first argmin of squared Euclidean distance (np.argmin tie rule);
  neighbourhood h = exp(-d2_grid / (2 sigma^2)) over ALL 40 nodes
  (pure Gaussian, no cutoff; far nodes get ~0 weight anyway);
  alpha_t = 0.5 * (0.01/0.5)^(t/(T-1))  -> exactly 0.5 at t=0, 0.01 at t=T-1
  sigma_t = 3.0 * (0.5/3.0)^(t/(T-1))   -> exactly 3.0 at t=0, 0.5 at t=T-1
- Quantisation error = mean Euclidean distance sample -> its BMU.
- Topographic error = fraction of samples whose 1st and 2nd BMU are NOT
  8-neighbours (Chebyshev distance <= 1) on the grid.
- Purity = (sum over nodes of majority-species count) / total samples.
"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure, grid_imshow, jitter_in_cells

SEED = 42
ROWS, COLS = 8, 5
STEPS = 10_000
A0, A1 = 0.5, 0.01
S0, S1 = 3.0, 0.5


# ---------------------------------------------------------------- data
def load_iris(path="iris.csv"):
    hdr = np.char.strip(np.loadtxt(path, dtype=str, delimiter=",", max_rows=1), '"')
    X = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1, 2, 3))
    sp = np.char.strip(np.genfromtxt(path, delimiter=",", skip_header=1,
                                     usecols=4, dtype=str), '"')
    names = np.unique(sp)                      # sorted: setosa, versicolor, virginica
    species = np.searchsorted(names, sp)
    Z = (X - X.mean(axis=0)) / X.std(axis=0)   # ddof=0
    feats = [str(h) for h in hdr if str(h) != "Species"]
    return Z, species, feats, [str(n) for n in names]


# ---------------------------------------------------------------- schedules (shared by BOTH versions)
def schedule(t, T):
    alpha = A0 * (A1 / A0) ** (t / (T - 1))
    sigma = S0 * (S1 / S0) ** (t / (T - 1))
    return alpha, sigma


# ---------------------------------------------------------------- vectorised SOM
def train_som(X, rows=ROWS, cols=COLS, steps=STEPS, T=STEPS, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(X)
    W = X[rng.integers(0, n, rows * cols)].copy()      # init from random data rows
    k = np.arange(rows * cols)
    r, c = np.divmod(k, cols)
    D2 = (r[:, None] - r[None, :]) ** 2 + (c[:, None] - c[None, :]) ** 2  # (40,40)
    bmus = np.empty(steps, dtype=np.int64)
    for t in range(steps):
        alpha, sigma = schedule(t, T)
        x = X[rng.integers(0, n)]                      # ONE random sample per step
        b = int(np.argmin(((W - x) ** 2).sum(axis=1)))  # first minimum on ties
        bmus[t] = b
        h = np.exp(-D2[b] / (2.0 * sigma * sigma))     # Gaussian, all nodes
        W += (alpha * h)[:, None] * (x - W)
    return W, bmus


# ---------------------------------------------------------------- plain-loop reference SOM
def train_som_reference(Xl, W_init, sample_order, steps, cols=COLS, T=STEPS):
    """Obviously-correct version: plain Python loops, same formulas, same tie rule.
    Xl: list of lists of floats. W_init: list of 40 lists. Strict '<' keeps the
    FIRST minimum, exactly like np.argmin."""
    W = [list(w) for w in W_init]
    d = len(W[0])
    bmus = []
    for t in range(steps):
        alpha, sigma = schedule(t, T)
        x = Xl[sample_order[t]]
        best_k, best_d = 0, None
        for k in range(len(W)):
            s = 0.0
            for f in range(d):
                diff = W[k][f] - x[f]
                s += diff * diff
            if best_d is None or s < best_d:
                best_d, best_k = s, k
        bmus.append(best_k)
        rb, cb = divmod(best_k, cols)
        for k in range(len(W)):
            rk, ck = divmod(k, cols)
            h = math.exp(-((rk - rb) ** 2 + (ck - cb) ** 2) / (2.0 * sigma * sigma))
            for f in range(d):
                W[k][f] += alpha * h * (x[f] - W[k][f])
    return np.array(W), bmus


# ---------------------------------------------------------------- metrics
def dist_matrix(X, W):
    return ((X[:, None, :] - W[None, :, :]) ** 2).sum(axis=-1)   # (n, nodes)


def metrics(W, X, species, rows=ROWS, cols=COLS):
    D2 = dist_matrix(X, W)
    order = np.argsort(D2, axis=1, kind="stable")   # stable -> first-min rule
    b1, b2 = order[:, 0], order[:, 1]
    qe = float(np.sqrt(D2[np.arange(len(X)), b1]).mean())
    r1, c1 = np.divmod(b1, cols)
    r2, c2 = np.divmod(b2, cols)
    adjacent = (np.abs(r1 - r2) <= 1) & (np.abs(c1 - c2) <= 1)   # 8-neighbourhood
    te = float((~adjacent).mean())
    used = int(len(np.unique(b1)))
    num = 0
    for node in range(rows * cols):
        m = b1 == node
        if m.any():
            num += int(np.bincount(species[m], minlength=3).max())
    return dict(qe=qe, te=te, used=used, purity=num / len(X), b1=b1)


# ---------------------------------------------------------------- hand-made tests
def hand_tests():
    # QE: 1x2 map W=[[0,0],[3,4]], X=[[1,0],[0,1]]: both samples at distance 1 -> QE=1.0
    W = np.array([[0.0, 0.0], [3.0, 4.0]])
    X = np.array([[1.0, 0.0], [0.0, 1.0]])
    m = metrics(W, X, np.zeros(2, int), rows=1, cols=2)
    assert abs(m["qe"] - 1.0) < 1e-12 and m["b1"].tolist() == [0, 0] and m["te"] == 0.0
    # TE: 1x3 map, nodes at cols 0,1,2 with W=[[0,0],[9,0],[3,0]]
    # sample (0.5,0): d2 = 0.25, 72.25, 6.25 -> BMU 0, 2nd 2 -> not adjacent -> error
    # sample (5,0):   d2 = 25, 16, 4         -> BMU 2, 2nd 1 -> adjacent  -> ok  => TE=0.5
    W3 = np.array([[0.0, 0.0], [9.0, 0.0], [3.0, 0.0]])
    X3 = np.array([[0.5, 0.0], [5.0, 0.0]])
    m3 = metrics(W3, X3, np.zeros(2, int), rows=1, cols=3)
    assert abs(m3["te"] - 0.5) < 1e-12, m3["te"]
    # Purity: 1x2 map W=[[0,0],[10,10]]; X gives assignments [0,0,1,1];
    # species [0,1,1,1] -> node0 majority 1, node1 majority 2 -> (1+2)/4 = 0.75
    Wp = np.array([[0.0, 0.0], [10.0, 10.0]])
    Xp = np.array([[0.0, 0.0], [0.1, 0.0], [10.0, 10.0], [9.9, 10.0]])
    mp = metrics(Wp, Xp, np.array([0, 1, 1, 1]), rows=1, cols=2)
    assert mp["b1"].tolist() == [0, 0, 1, 1] and abs(mp["purity"] - 0.75) < 1e-12
    # reference vs vectorised on a tiny random case (same start, same sample order)
    Xt = np.random.default_rng(99).normal(size=(6, 2))
    rng = np.random.default_rng(0)          # fresh stream: train_som draws init FIRST
    W0t = Xt[rng.integers(0, 6, 4)].copy()
    order_t = [int(rng.integers(0, 6)) for _ in range(50)]
    Wv, bv = train_som(Xt, rows=2, cols=2, steps=50, T=50, seed=0)
    Wr, br = train_som_reference(Xt.tolist(), W0t.tolist(), order_t, 50, cols=2, T=50)
    assert np.array_equal(bv, np.array(br)) and np.allclose(Wv, Wr, atol=1e-12)
    print("hand tests passed: QE=1.0, TE=0.5, purity=0.75, tiny-case vectorised==reference")


# ---------------------------------------------------------------- plots
def umatrix(W, rows=ROWS, cols=COLS):
    """Mean Euclidean distance from each node to its existing 8-neighbours."""
    k = np.arange(rows * cols)
    r, c = np.divmod(k, cols)
    D = np.linalg.norm(W[:, None, :] - W[None, :, :], axis=2)
    U = np.zeros(rows * cols)
    for kk in range(rows * cols):
        nb = [i * cols + j for i, j in zip(r, c)
              if abs(i - r[kk]) <= 1 and abs(j - c[kk]) <= 1 and (i, j) != (r[kk], c[kk])]
        U[kk] = D[kk, nb].mean()
    return U.reshape(rows, cols)


def make_plots(W, b1, species, feat_names, sp_names):
    fig = plt.figure(figsize=(6.0, 4.6), constrained_layout=True)
    axes = fig.subplots(1, 3)
    # panel 1: U-matrix (all 4 features)
    im0 = grid_imshow(axes[0], umatrix(W), origin="lower", cmap="viridis")
    fig.colorbar(im0, ax=axes[0], pad=0.02)
    axes[0].set_title("U-matrix\nmean 8-nbr dist", fontsize=9)
    axes[0].set_xlabel("col", fontsize=9); axes[0].set_ylabel("row", fontsize=9)
    # panel 2: samples on the grid, jittered, colour AND marker per species
    cells = np.stack([b1 % COLS, b1 // COLS], axis=1)          # jitter_in_cells wants (col,row)
    jit = jitter_in_cells(cells, np.random.default_rng(7), min_dist=0.15, tries=400)
    styles = [(sp_names[0], "o", "tab:blue"),
              (sp_names[1], "s", "tab:red"),
              (sp_names[2], "^", "tab:green")]
    for code, (name, marker, color) in enumerate(styles):
        m = species == code
        axes[1].scatter(jit[m, 0], jit[m, 1], s=13, c=color, marker=marker,
                        label=name, edgecolors="k", linewidths=0.3)
    for cx in range(COLS + 1):
        axes[1].axvline(cx - 0.5, color="0.75", lw=0.6)
    for ry in range(ROWS + 1):
        axes[1].axhline(ry - 0.5, color="0.75", lw=0.6)
    axes[1].set_xlim(-0.5, COLS - 0.5); axes[1].set_ylim(-0.5, ROWS - 0.5)
    axes[1].set_xticks(range(COLS)); axes[1].set_yticks(range(ROWS))
    axes[1].set_title("samples on map\n(8x5, jittered)", fontsize=9)
    axes[1].set_xlabel("col", fontsize=9); axes[1].set_ylabel("row", fontsize=9)
    # panel 3: one component plane
    col_plot = 2
    print(f"component plane column: index {col_plot} -> '{feat_names[col_plot]}'")
    im2 = grid_imshow(axes[2], W[:, col_plot].reshape(ROWS, COLS),
                      origin="lower", cmap="viridis")
    fig.colorbar(im2, ax=axes[2], pad=0.02)
    axes[2].set_title(f"component plane\n{feat_names[col_plot]}", fontsize=9)
    axes[2].set_xlabel("col", fontsize=9); axes[2].set_ylabel("row", fontsize=9)
    handles = [plt.Line2D([0], [0], marker=mk, color="w", markerfacecolor=col,
                          markeredgecolor="k", label=nm, markersize=6)
               for nm, mk, col in styles]
    fig.legend(handles, [h.get_label() for h in handles],
               loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    problems = check_figure(fig)
    assert not problems, f"figure problems: {problems}"
    fig.savefig("som_results.png", dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    hand_tests()
    Z, species, feat_names, sp_names = load_iris()
    n = len(Z)
    print(f"iris: {n} samples, features {feat_names}, species {sp_names}")

    # reproduce the vectorised RNG stream: init draw, then one sample draw per step
    W0 = Z[np.random.default_rng(SEED).integers(0, n, ROWS * COLS)].copy()
    rng_b = np.random.default_rng(SEED)
    _ = rng_b.integers(0, n, ROWS * COLS)                       # consume init draw
    order200 = [int(rng_b.integers(0, n)) for _ in range(200)]

    # --- reference check on the first 200 steps (same start, same sample order) ---
    Wv200, bv200 = train_som(Z, steps=200, T=STEPS, seed=SEED)
    Wr200, br200 = train_som_reference(Z.tolist(), W0.tolist(), order200, 200, T=STEPS)
    same_bmu200 = np.array_equal(bv200, np.array(br200))
    maxdiff200 = float(np.abs(Wv200 - Wr200).max())
    print(f"reference check, first 200 steps: BMU sequences identical = {same_bmu200}, "
          f"max |weight diff| = {maxdiff200:.3e}")
    assert same_bmu200 and np.allclose(Wv200, Wr200, atol=1e-12)

    # --- full 10000-step run, vectorised ---
    W, bmus = train_som(Z, steps=STEPS, T=STEPS, seed=SEED)
    rng_c = np.random.default_rng(SEED)
    _ = rng_c.integers(0, n, ROWS * COLS)
    order_full = [int(rng_c.integers(0, n)) for _ in range(STEPS)]
    Wr_full, br_full = train_som_reference(Z.tolist(), W0.tolist(), order_full, STEPS, T=STEPS)
    same_bmu = np.array_equal(bmus, np.array(br_full))
    maxdiff = float(np.abs(W - Wr_full).max())
    print(f"reference check, FULL 10000 steps: BMU sequences identical = {same_bmu}, "
          f"max |weight diff| = {maxdiff:.3e}, allclose = {np.allclose(W, Wr_full, atol=1e-12)}")
    assert same_bmu and np.allclose(W, Wr_full, atol=1e-12)

    # --- metrics, before vs after training ---
    m0 = metrics(W0, Z, species)
    m1 = metrics(W, Z, species)
    print(f"quantisation error (mean dist to BMU): untrained = {m0['qe']:.4f}  ->  trained = {m1['qe']:.4f}")
    print(f"topographic error (8-neighbour):       {m1['te']:.4f}")
    print(f"nodes used: {m1['used']} / {ROWS * COLS}")
    print(f"purity (majority-species fraction):    {m1['purity']:.4f}")
    for code, name in enumerate(sp_names):
        occ = len(np.unique(m1["b1"][species == code]))
        print(f"  {name:10s}: {int((species == code).sum()):3d} samples on {occ} nodes")

    # --- save CSVs ---
    assign = np.stack([np.array(sp_names)[species], m1["b1"] // COLS, m1["b1"] % COLS],
                      axis=1).astype(object)
    np.savetxt("node_assignments.csv", assign, delimiter=",", fmt="%s",
               header="species,grid_row,grid_col", comments="")
    wrows = np.empty((ROWS * COLS, 2 + Z.shape[1]))
    wrows[:, 0], wrows[:, 1] = np.divmod(np.arange(ROWS * COLS), COLS)
    wrows[:, 2:] = W
    fmt = ",".join(["%d", "%d"] + ["%.6f"] * Z.shape[1])
    np.savetxt("som_weights.csv", wrows, delimiter=",", fmt=fmt,
               header="node_row,node_col," + ",".join(feat_names), comments="")
    with open("node_assignments.csv") as f:
        print("node_assignments.csv columns:", f.readline().strip())
    with open("som_weights.csv") as f:
        print("som_weights.csv columns:     ", f.readline().strip())

    # --- plot ---
    make_plots(W, m1["b1"], species, feat_names, sp_names)
    print("saved: node_assignments.csv, som_weights.csv, som_results.png")


if __name__ == "__main__":
    main()
