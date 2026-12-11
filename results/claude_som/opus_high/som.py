"""Self-Organizing Map on iris (NumPy only for the SOM).

Grid layout used everywhere in this project:
  8 rows x 5 columns, node index k = row * 5 + col (row-major).
  Row 0 is drawn at the TOP of every plot, column 0 at the LEFT.

Outputs (in this folder):
  node_assignments.csv  one line per sample: its best matching unit (BMU)
  som_weights.csv       one line per node: grid position + 4 z-scored weights
  umatrix.csv           8 x 5 U-matrix, row-major, first line = grid row 0 (top)
"""
import csv
import sys

import numpy as np

SEED = 2026
ROWS, COLS = 8, 5
N_STEPS = 10_000
ALPHA0, ALPHA_END = 0.5, 0.01
SIGMA0, SIGMA_END = 3.0, 0.5


# ---------------------------------------------------------------- data
def load_iris(path="iris.csv"):
    """Read the CSV written by R's write.csv with the standard csv module."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    feat_names = header[:4]
    X = np.array([[float(v) for v in r[:4]] for r in rows])
    species = np.array([r[4] for r in rows])
    return X, species, feat_names


def zscore(X):
    # ddof=1 (sample sd), same as R's scale()
    return (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)


# ---------------------------------------------------------------- grid
def grid_coords(rows=ROWS, cols=COLS):
    """(n_nodes, 2) array of (row, col) for node k = row*cols + col."""
    r, c = np.divmod(np.arange(rows * cols), cols)
    return np.column_stack([r, c]).astype(float)


def schedule(t, start, end, n_steps=N_STEPS):
    """Exponential decay: start at t=0, exactly end at t=n_steps-1."""
    return start * (end / start) ** (t / (n_steps - 1))


# ---------------------------------------------------------------- fast (NumPy) version
def bmu_fast(W, x):
    d2 = ((W - x) ** 2).sum(axis=1)          # (n_nodes,)
    return int(np.argmin(d2))                 # ties -> first (lowest) index


def update_fast(W, x, b, coords, alpha, sigma):
    g2 = ((coords - coords[b]) ** 2).sum(axis=1)       # grid distance^2, (n_nodes,)
    h = np.exp(-g2 / (2.0 * sigma ** 2))                # Gaussian neighbourhood
    W += alpha * h[:, None] * (x - W)                   # (n_nodes, n_feat)
    return W


# ---------------------------------------------------------------- reference (plain loops)
def bmu_ref(W, x):
    best_k, best_d = -1, float("inf")
    for k in range(len(W)):
        d = 0.0
        for j in range(len(x)):
            d += (W[k][j] - x[j]) ** 2
        if d < best_d:                        # strict <, so ties keep the first index
            best_k, best_d = k, d
    return best_k


def update_ref(W, x, b, coords, alpha, sigma):
    import math
    for k in range(len(W)):
        g2 = (coords[k][0] - coords[b][0]) ** 2 + (coords[k][1] - coords[b][1]) ** 2
        h = math.exp(-g2 / (2.0 * sigma ** 2))
        for j in range(len(x)):
            W[k][j] = W[k][j] + alpha * h * (x[j] - W[k][j])
    return W


# ---------------------------------------------------------------- training
def init_and_order(Xz, seed=SEED, n_steps=N_STEPS):
    """Initial weights = random distinct data rows; sample order = one random row per step."""
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(len(Xz), size=ROWS * COLS, replace=False)
    order = rng.integers(0, len(Xz), size=n_steps)
    return Xz[init_idx].copy(), order


def train(W0, Xz, order, fast=True, n_steps=N_STEPS):
    coords = grid_coords()
    if fast:
        W = W0.copy()
        for t, i in enumerate(order):
            a, s = schedule(t, ALPHA0, ALPHA_END, n_steps), schedule(t, SIGMA0, SIGMA_END, n_steps)
            update_fast(W, Xz[i], bmu_fast(W, Xz[i]), coords, a, s)
        return W
    W = W0.tolist()
    C = coords.tolist()
    for t, i in enumerate(order):
        a, s = schedule(t, ALPHA0, ALPHA_END, n_steps), schedule(t, SIGMA0, SIGMA_END, n_steps)
        x = Xz[i].tolist()
        update_ref(W, x, bmu_ref(W, x), C, a, s)
    return np.array(W)


# ---------------------------------------------------------------- quality measures
def all_bmus(W, Xz):
    d2 = ((Xz[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)   # (n_samples, n_nodes)
    order = np.argsort(d2, axis=1, kind="stable")
    return order[:, 0], order[:, 1], np.sqrt(d2[np.arange(len(Xz)), order[:, 0]])


def topographic_error(b1, b2, coords):
    # 8-neighbourhood: 2nd BMU must be within Chebyshev distance 1 of the 1st BMU
    cheb = np.abs(coords[b1] - coords[b2]).max(axis=1)
    return float(np.mean(cheb > 1))


def purity(b1, species):
    total = 0
    for k in np.unique(b1):
        _, counts = np.unique(species[b1 == k], return_counts=True)
        total += counts.max()
    return total / len(species)


def umatrix(W, rows=ROWS, cols=COLS):
    """Mean Euclidean distance (all 4 features) from each node to its 8 grid neighbours."""
    Wg = W.reshape(rows, cols, -1)
    U = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            ds = [np.linalg.norm(Wg[r, c] - Wg[rr, cc])
                  for rr in range(r - 1, r + 2) for cc in range(c - 1, c + 2)
                  if (rr, cc) != (r, c) and 0 <= rr < rows and 0 <= cc < cols]
            U[r, c] = np.mean(ds)
    return U


# ---------------------------------------------------------------- self checks
def tiny_known_example():
    """1x2 grid, 1 feature, worked out by hand."""
    W = np.array([[0.0], [1.0]])
    coords = np.array([[0.0, 0.0], [0.0, 1.0]])
    x = np.array([0.9])
    b = bmu_fast(W, x)                      # |0.9-1| < |0.9-0| -> node 1
    update_fast(W, x, b, coords, alpha=0.5, sigma=1.0)
    # node1: h=1      -> 1 + 0.5*1*(0.9-1)            = 0.95
    # node0: h=e^-0.5 -> 0 + 0.5*0.6065307*(0.9-0)    = 0.272939
    expect = np.array([[0.5 * np.exp(-0.5) * 0.9], [0.95]])
    ok = b == 1 and np.allclose(W, expect)
    print(f"tiny hand example: bmu={b} W={W.ravel().round(6)} expected={expect.ravel().round(6)} ok={ok}")
    return ok


def reference_check(Xz, n_check=200):
    W0, order = init_and_order(Xz)
    coords = grid_coords()
    Wf, Wr, C = W0.copy(), W0.tolist(), coords.tolist()
    same_bmu = True
    for t in range(n_check):
        i = order[t]
        a, s = schedule(t, ALPHA0, ALPHA_END), schedule(t, SIGMA0, SIGMA_END)
        bf, br = bmu_fast(Wf, Xz[i]), bmu_ref(Wr, Xz[i].tolist())
        same_bmu &= bf == br
        update_fast(Wf, Xz[i], bf, coords, a, s)
        update_ref(Wr, Xz[i].tolist(), br, C, a, s)
    diff = np.abs(Wf - np.array(Wr)).max()
    print(f"reference check, first {n_check} steps: all BMUs equal={same_bmu}, max |W_fast - W_ref| = {diff:.2e}")
    return same_bmu and diff < 1e-12


# ---------------------------------------------------------------- main
def main():
    X, species, feat = load_iris()
    print("X.shape", X.shape, "species", dict(zip(*np.unique(species, return_counts=True))))
    Xz = zscore(X)
    print("Xz.shape", Xz.shape, "means", Xz.mean(0).round(12), "sds", Xz.std(0, ddof=1).round(12))

    ok1 = tiny_known_example()
    ok2 = reference_check(Xz)

    W0, order = init_and_order(Xz)
    print("W0.shape", W0.shape, "order.shape", order.shape,
          f"schedule ends: alpha {schedule(0, ALPHA0, ALPHA_END):.3f}->{schedule(N_STEPS-1, ALPHA0, ALPHA_END):.3f}, "
          f"sigma {schedule(0, SIGMA0, SIGMA_END):.3f}->{schedule(N_STEPS-1, SIGMA0, SIGMA_END):.3f}")
    W = train(W0, Xz, order, fast=True)
    print("W.shape", W.shape)

    # full-length comparison as an extra check (loops are slow but 10k steps is fine)
    Wref = train(W0, Xz, order, fast=False)
    full_diff = np.abs(W - Wref).max()
    print(f"full 10,000-step run: max |W_fast - W_ref| = {full_diff:.2e}")

    coords = grid_coords()
    b1, b2, dist = all_bmus(W, Xz)
    qe = dist.mean()
    te = topographic_error(b1, b2, coords)
    used = len(np.unique(b1))
    pur = purity(b1, species)
    print(f"quantisation error (mean Euclidean dist, z-units): {qe:.4f}")
    print(f"topographic error (8 neighbours): {te:.4f}  ({int(round(te*len(Xz)))} of {len(Xz)} samples)")
    print(f"nodes used: {used} of {ROWS*COLS}")
    print(f"purity vs species: {pur:.4f}")

    # baseline: the untrained map has data rows at random grid places, so its
    # topographic error should be high. (Its QE is NOT a fair baseline: 40 samples
    # sit exactly on a node and have distance 0.)
    i1, i2, d0 = all_bmus(W0, Xz)
    print(f"(baseline) initial map: topographic error {topographic_error(i1, i2, coords):.4f}, "
          f"QE {d0.mean():.4f} (QE low only because nodes are copies of 40 data rows)")

    with open("node_assignments.csv", "w", newline="") as f:
        w = csv.writer(f)
        cols = ["sample", "species", "bmu_node", "bmu_row", "bmu_col", "qe_dist"]
        w.writerow(cols)
        for s in range(len(Xz)):
            w.writerow([s + 1, species[s], b1[s], int(coords[b1[s], 0]), int(coords[b1[s], 1]), f"{dist[s]:.6f}"])
    print("node_assignments.csv columns:", cols)

    with open("som_weights.csv", "w", newline="") as f:
        w = csv.writer(f)
        cols = ["node", "row", "col"] + feat
        w.writerow(cols)
        for k in range(len(W)):
            w.writerow([k, int(coords[k, 0]), int(coords[k, 1])] + [f"{v:.8f}" for v in W[k]])
    print("som_weights.csv columns:", cols, "(weights are z-scored)")

    U = umatrix(W)
    print("U.shape", U.shape, "min/max", U.min().round(3), U.max().round(3))
    np.savetxt("umatrix.csv", U, delimiter=",", fmt="%.8f")
    print("umatrix.csv: 8 lines x 5 values, line 1 = grid row 0 (top)")

    if not (ok1 and ok2 and full_diff < 1e-9):
        sys.exit("SELF CHECK FAILED")


if __name__ == "__main__":
    main()
