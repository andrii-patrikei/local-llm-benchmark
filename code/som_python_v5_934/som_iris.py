#!/usr/bin/env python3
"""
Self-Organizing Map (SOM) on the iris data - single file, NumPy only for the SOM.

Data   : iris.csv (exported from R with write.csv(iris, "iris.csv")),
         4 features Z-scored (population std, ddof=0).
SOM    : 8 x 5 grid (rows x cols, row-major), weights initialised from random
         data rows, 10,000 steps with ONE random sample per step (uniform,
         with replacement), Gaussian neighbourhood h = exp(-d2 / (2 sigma^2))
         with d2 = squared GRID distance between node and BMU (standard SOM:
         h depends on node positions, not on weight vectors),
         alpha 0.5 -> 0.01 and sigma 3.0 -> 0.5, both decaying exponentially:
         v_t = v0 * (v_end / v0)**(t / (T-1)), t = 0..T-1 (ends exactly on v_end).
Seed   : numpy.random.default_rng(20261212); plot jitter uses a second generator.
Checks : a plain-Python-loop reference BMU + update is run over the FULL 10,000
         steps from the same start and the same sample order and compared with
         the vectorised version at checkpoints (must be bit-identical; numpy.argmin
         returns the FIRST minimum, matching the strict '<' in the reference loop).
Outputs: node_assignments.csv, som_weights.csv, som_iris.png.
"""
import csv
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure, grid_imshow, jitter_in_cells

SEED   = 20261212
NX, NY = 8, 5                       # grid rows x cols
STEPS  = 10_000
ALPHA0, ALPHA1 = 0.5, 0.01
SIGMA0, SIGMA1 = 3.0, 0.5
CHECKPOINTS = {0, 1, 2, 3, 5, 10, 50, 100, 1_000, 5_000, 9_999}
COMP_PLANE_COL = "Petal.Length"     # component-plane column (printed at runtime)

# ---------------------------------------------------------------- data

def read_iris(path):
    xs, species = [], []
    with open(path, newline="") as fh:
        rdr = csv.reader(fh)
        next(rdr)                                  # header
        for row in rdr:
            if len(row) < 5 or not row[0]:
                continue
            xs.append([float(v) for v in row[:4]])
            species.append(row[4].strip().strip('"'))
    return np.asarray(xs), np.asarray(species)

# ------------------------------------------------- vectorised SOM ops

def bmu_fast(W, x):
    """BMU of x in W (nx, ny, f); first minimum wins (numpy.argmin rule)."""
    d2 = ((W - x) ** 2).sum(axis=2)               # (nx, ny) per-node squared dist
    return np.unravel_index(int(np.argmin(d2)), W.shape[:2])


II = np.arange(NX)[:, None]      # grid row indices, used by the neighbourhood
JJ = np.arange(NY)[None, :]      # grid column indices


def update_fast(W, x, bi, bj, alpha, sigma):
    d2 = (II - bi) ** 2 + (JJ - bj) ** 2           # grid distance (exact ints)
    h = np.exp(-d2 / (2.0 * sigma * sigma))
    W += (alpha * h)[..., None] * (x - W)

# --------------------------------------- reference ops (plain loops)

def bmu_ref(W, x):
    best, best_d = None, math.inf
    for i in range(len(W)):
        for j in range(len(W[0])):
            s = 0.0
            for k in range(len(x)):
                diff = W[i][j][k] - x[k]
                s += diff * diff
            if s < best_d:                          # strict '<' -> first minimum
                best_d, best = s, (i, j)
    return best


def update_ref(W, x, bi, bj, alpha, sigma):
    two_s2 = 2.0 * sigma * sigma
    for i in range(len(W)):
        for j in range(len(W[0])):
            di, dj = i - bi, j - bj
            d2 = di * di + dj * dj                 # grid distance (standard SOM)
            h = math.exp(-d2 / two_s2)
            for k in range(len(x)):
                W[i][j][k] += alpha * h * (x[k] - W[i][j][k])

# ------------------------------------------------------------ metrics

def assignments(Xz, W):
    """BMU per sample. Returns (ai, aj, D) with D = squared distances (n, nx, ny)."""
    D = ((Xz[:, None, None, :] - W[None]) ** 2).sum(-1)
    flat = np.argmin(D.reshape(len(Xz), -1), axis=1)
    ai, aj = np.unravel_index(flat, W.shape[:2])
    return ai, aj, D


def quantisation_error(D, ai, aj):
    """Mean Euclidean distance from each sample to its BMU."""
    return float(np.mean([np.sqrt(D[k, ai[k], aj[k]]) for k in range(len(D))]))


def topographic_error(D):
    """Fraction of samples whose best and 2nd-best BMU are NOT 8-adjacent
    (Chebyshev distance > 1). Stable sort => ties resolved by index order."""
    n, nx, ny = D.shape
    order = np.argsort(D.reshape(n, -1), axis=1, kind="stable")
    b, s = order[:, 0], order[:, 1]
    cheb = np.maximum(np.abs(b // ny - s // ny), np.abs(b % ny - s % ny))
    return float(np.mean(cheb > 1))


def purity(species, ai, aj):
    """Weighted majority purity: fraction of samples whose NODE's majority
    species matches. Ties broken alphabetically."""
    nodes = {}
    for k, sp in enumerate(species):
        nodes.setdefault((ai[k], aj[k]), []).append(sp)
    ok = 0
    for members in nodes.values():
        counts = {}
        for sp in members:
            counts[sp] = counts.get(sp, 0) + 1
        majority = max(sorted(counts), key=counts.get)
        ok += counts[majority]
    return ok / len(species)


def used_nodes(ai, aj, total):
    return len(set(zip(ai, aj))) / total

# --------------------------------------------------- tiny self-tests

def self_tests():
    print("--- small hand-checked tests ---")
    # BMU on a 2x2 map: x=(0.9,0.1) is closest to node (1,0)  [d2=0.02]
    W = np.array([[[0., 0.]], [[1., 0.]], [[0., 1.]], [[2., 2.]]])
    x = np.array([0.9, 0.1])
    assert bmu_fast(W, x) == (1, 0) and bmu_ref(W, x) == (1, 0), "BMU test"
    # tie between two identical nodes -> first index (0,0) in BOTH versions
    Wt = np.array([[[1., 1.]], [[1., 1.]]])
    xt = np.array([1., 1.])
    assert bmu_fast(Wt, xt) == (0, 0) and bmu_ref(Wt, xt) == (0, 0), "tie test"
    # QE: single node at (1,0); samples (0,0) and (2,0) -> distance 1 each -> QE 1.0
    Wq = np.array([[[1., 0.]]])
    Xq = np.array([[0., 0.], [2., 0.]])
    ai, aj, D = assignments(Xq, Wq)
    assert quantisation_error(D, ai, aj) == 1.0, "QE test"
    # Topographic uses GRID INDEX adjacency. 1x3 map, weights (0,0),(0,10),(1,0):
    #   Sample (0,0): best idx0 (d2=0), 2nd idx2 (d2=1) -> cheb=2 -> error.
    #   Sample (0,5): best tied idx0/idx1 (d2=25), stable sort -> 2nd idx1
    #     -> cheb=1 -> ok.  => TE = 0.5
    Ws = np.array([[[0., 0.]], [[0., 10.]], [[1., 0.]]])         # shape (1,3,2)
    Xs = np.array([[0., 0.], [0., 5.]])
    _, _, Ds = assignments(Xs, Ws)
    assert abs(topographic_error(Ds) - 0.5) < 1e-12, "TE test"
    # Purity: node0 = {a,a}, node1 = {b,c} (tie -> 'b' alphabetical) -> (2+1)/4 = 0.75
    sp = np.array(["a", "a", "b", "c"])
    ait = np.array([0, 0, 1, 1])
    ajt = np.array([0, 0, 1, 1])
    assert purity(sp, ait, ajt) == 0.75, "purity test"
    # same column, different rows -> DIFFERENT nodes, each pure -> purity 1.0
    # (the old column-only grouping would have merged them into {a,b} -> 0.5)
    assert purity(np.array(["a", "b"]), np.array([0, 1]),
                  np.array([0, 0])) == 1.0, "purity node-key test"
    # used nodes: 2 samples on 2 distinct nodes of a 2x2 map -> 2/4 = 0.5
    assert used_nodes(np.array([0, 0]), np.array([0, 1]), 4) == 0.5, "used test"
    assert used_nodes(np.array([0, 1]), np.array([0, 1]), 2) == 1.0, "used test 2"
    print("all small tests passed")

# ------------------------------------------------------------ training

def train(W, Xz, order, use_ref):
    bmu = bmu_ref if use_ref else bmu_fast
    upd = update_ref if use_ref else update_fast
    snaps, bmu_log = {}, []
    for t in range(STEPS):
        frac = t / (STEPS - 1)
        alpha = ALPHA0 * (ALPHA1 / ALPHA0) ** frac
        sigma = SIGMA0 * (SIGMA1 / SIGMA0) ** frac
        x = Xz[order[t]]
        b = bmu(W, x)
        bmu_log.append(b)
        upd(W, x, b[0], b[1], alpha, sigma)
        if t in CHECKPOINTS:
            snaps[t] = W.copy()
    return snaps, bmu_log

# ------------------------------------------------------------- plots

def umatrix(W):
    """Mean Euclidean distance between each node and its 8 neighbours."""
    U = np.zeros((NX, NY))
    for i in range(NX):
        for j in range(NY):
            ds = []
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    a, b = i + di, j + dj
                    if (di, dj) != (0, 0) and 0 <= a < NX and 0 <= b < NY:
                        ds.append(np.linalg.norm(W[i, j] - W[a, b]))
            U[i, j] = np.mean(ds)
    return U


def make_plot(W, ai, aj, species, header):
    species_names = sorted(set(species))
    markers = {"setosa": "o", "versicolor": "s", "virginica": "^"}
    colors  = {"setosa": "tab:blue", "versicolor": "tab:orange", "virginica": "tab:green"}

    fig = plt.figure(constrained_layout=True, figsize=(8.5, 3.1))
    axes = fig.subplots(1, 3)

    # panel 1: U-matrix (all 4 features)
    im1 = grid_imshow(axes[0], umatrix(W), origin="lower", cmap="viridis")
    axes[0].set_title("U-matrix (mean 8-neighbour\ndistance, all 4 features)", fontsize=9)
    axes[0].set_xlabel("node column (0-4)", fontsize=8)
    axes[0].set_ylabel("node row (0-7)", fontsize=8)
    fig.colorbar(im1, ax=axes[0], shrink=0.75)

    # panel 2: samples on the grid, jittered inside their BMU cell
    rng_plot = np.random.default_rng(SEED + 1)
    cells = np.stack([aj, ai], axis=1)              # (col, row) for jitter_in_cells
    pos = jitter_in_cells(cells, rng_plot)
    ax2 = axes[1]
    ax2.set_xlim(-0.5, NY - 0.5)
    ax2.set_ylim(-0.5, NX - 0.5)
    ax2.set_xticks(range(NY))
    ax2.set_yticks(range(NX))
    ax2.set_xticks(np.arange(-0.5, NY, 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, NX, 1), minor=True)
    ax2.grid(which="minor", color="0.8", lw=0.5)
    ax2.tick_params(which="minor", bottom=False, left=False)
    for sp in species_names:
        m = species == sp
        ax2.scatter(pos[m, 0], pos[m, 1], c=colors[sp], marker=markers[sp],
                    s=20, alpha=0.9, label=sp, linewidths=0)
    ax2.set_title("Samples on grid (jittered in BMU cell)", fontsize=9)
    ax2.set_xlabel("node column (0-4)", fontsize=8)
    ax2.set_ylabel("node row (0-7)", fontsize=8)

    # panel 3: one component plane
    col = header.index(COMP_PLANE_COL)
    print(f"component plane column: '{header[col]}' (Z-scored, CSV column index {col})")
    im3 = grid_imshow(axes[2], W[:, :, col], origin="lower", cmap="viridis")
    axes[2].set_title(f"Component plane:\n{header[col]} (Z-scored)", fontsize=9)
    axes[2].set_xlabel("node column (0-4)", fontsize=8)
    axes[2].set_ylabel("node row (0-7)", fontsize=8)
    fig.colorbar(im3, ax=axes[2], shrink=0.75)

    handles = [plt.Line2D([], [], color=colors[sp], marker=markers[sp], ls="")
               for sp in species_names]
    fig.legend(handles, species_names, loc="outside lower center", ncol=3, fontsize=8)

    problems = check_figure(fig)
    print("check_figure problems:", problems if problems else "none")
    fig.savefig("som_iris.png", dpi=70)
    print("saved som_iris.png")

# -------------------------------------------------------------- main

def main():
    header_line = open("iris.csv").readline().strip()
    header = [c.strip('"') for c in header_line.split(",")]
    X, species = read_iris("iris.csv")
    mu, sd = X.mean(axis=0), X.std(axis=0)          # ddof=0 population std
    Xz = (X - mu) / sd
    print(f"data: {X.shape[0]} samples x {X.shape[1]} features; "
          f"species: {sorted(set(species))}")

    rng = np.random.default_rng(SEED)
    W0 = Xz[rng.integers(0, len(Xz), (NX, NY))].copy()   # init from random data rows
    order = rng.integers(0, len(Xz), STEPS)               # one random sample per step

    ai0, aj0, D0 = assignments(Xz, W0)
    qe_before = quantisation_error(D0, ai0, aj0)
    print(f"quantisation error BEFORE training (random init): {qe_before:.4f}")

    snaps_f, log_f = train(W0.copy(), Xz, order, use_ref=False)
    snaps_r, log_r = train(W0.copy(), Xz, order, use_ref=True)

    print("reference check (vectorised vs plain loops, same start + sample order):")
    max_md, all_same = 0.0, True
    for t in sorted(snaps_f):
        same = bool(np.array_equal(snaps_f[t], snaps_r[t]))
        md = float(np.abs(snaps_f[t] - snaps_r[t]).max())
        max_md = max(max_md, md)
        all_same &= same
        print(f"  step {t:>5}: bit-identical={same}  max|diff|={md:.3e}")
    Wf = snaps_f[STEPS - 1]
    bmu_same = log_f == log_r
    mism = sum(bmu_fast(Wf, Xz[k]) != bmu_ref(Wf, Xz[k]) for k in range(len(Xz)))
    final_same = bool(np.array_equal(Wf, snaps_r[STEPS - 1]))
    print(f"  BMU sequence over all {STEPS} steps identical: {bmu_same}")
    print(f"  BMU routine on all {len(Xz)} samples with final weights: {mism} mismatches")
    print(f"  final weights bit-identical: {final_same}")
    ok = bmu_same and mism == 0 and max_md < 1e-12
    print("reference check:", "PASS" if ok else "FAIL",
          f"(max weight diff over checkpoints: {max_md:.3e})")

    ai, aj, D = assignments(Xz, Wf)
    qe_after = quantisation_error(D, ai, aj)
    te = topographic_error(D)
    used = used_nodes(ai, aj, NX * NY)
    pur = purity(species, ai, aj)
    print(f"quantisation error AFTER training:  {qe_after:.4f}  (before: {qe_before:.4f})")
    print(f"topographic error (8-neighbour):    {te:.4f}")
    print(f"nodes used: {int(used * NX * NY)} / {NX * NY}")
    print(f"purity (weighted majority):         {pur:.4f}")

    wcols = ["node_x", "node_y", "sepal_length_z", "sepal_width_z",
             "petal_length_z", "petal_width_z"]
    acols = ["sample_index", "species", "node_x", "node_y"]
    with open("som_weights.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(wcols)
        for i in range(NX):
            for j in range(NY):
                wr.writerow([i, j] + [f"{v:.6f}" for v in Wf[i, j]])
    with open("node_assignments.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(acols)
        for k in range(len(Xz)):
            wr.writerow([k, species[k], ai[k], aj[k]])
    print("som_weights.csv columns:   ", wcols)
    print("node_assignments.csv columns:", acols)

    make_plot(Wf, ai, aj, species, header)


if __name__ == "__main__":
    self_tests()
    main()
