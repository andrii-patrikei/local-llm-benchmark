#!/usr/bin/env python3
"""Self-Organizing Map (SOM) on the iris data, in one file.

What is where
-------------
* SOM training, BMU search, error measures, U-matrix: NumPy only.
* Reference ("obviously correct") BMU search and update: plain Python loops.
* CSV files: read and written with the standard csv module.
* Plots: matplotlib PNGs plus one Plotly HTML for exploring. They are drawn
  from the saved CSV files (som_weights.csv, node_assignments.csv).

Grid layout (the same in every array, file and plot)
----------------------------------------------------
"8 x 5" is read as 8 columns (x = 0..7) by 5 rows (y = 0..4) = 40 nodes.
Node index k = row * 8 + col (row-major). Weights: array of shape (40, 4).
Grid images: arrays of shape (5, 8) indexed [row, col], drawn with
origin="lower", so row 0 is the BOTTOM row and column 0 is the LEFT column.

Run:  python som.py      (iris.csv must be in the same folder)
"""
import csv
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------- settings
SEED = 42
N_COLS, N_ROWS = 8, 5            # x by y
N_NODES = N_COLS * N_ROWS        # 40
N_STEPS = 10_000
ALPHA_START, ALPHA_END = 0.5, 0.01
SIGMA_START, SIGMA_END = 3.0, 0.5
FEATURES = ["Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width"]
LABEL = "Species"
COMPONENT = "Petal.Length"       # the one component plane that is plotted
N_DETAIL_STEPS = 5               # steps compared one by one (NumPy vs loops)
CHECKPOINTS = (0, 500, 1000, 2000, 5000, N_STEPS)
JITTER = 0.3                     # max jitter (in grid cells) in the samples plot
MIN_GAP = 0.15                   # min distance (cells) between jittered points = 9 px
MARKER_PX = math.sqrt(36) / 72 * 100   # scatter size s=36 pt^2 -> 6 pt = 8.3 px at dpi 100
EXTENT = (-0.5, N_COLS - 0.5, -0.5, N_ROWS - 0.5)
# Fixed plot layout in inches (no automatic layout: it misplaced titles with
# equal-aspect axes). Every panel, alone or side by side, has the same axes
# box: 4.8 x 3.0 in = 8 x 5 cells of 0.6 in, so every grid cell is a square.
PANEL_W, PANEL_H = 6.0, 4.6      # one panel = 600 x 460 px at dpi 100
AX_LEFT, AX_BOTTOM, AX_W = 0.75, 1.25, 4.8
AX_H = AX_W * N_ROWS / N_COLS    # 3.0
BELOW_Y = 0.5                    # distance (in) from the figure bottom to the colorbar / legend row
SPECIES_STYLE = {                # colour AND marker per species (mpl, plotly)
    "setosa":     ("#257de0", "o", "circle"),
    "versicolor": ("#f47230", "s", "square"),
    "virginica":  ("#00b894", "^", "triangle-up"),
}


# --------------------------------------------------------------------- data
def read_csv_rows(path):
    """Read a CSV file with the standard csv module -> (column names, rows)."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return reader.fieldnames, rows


def load_iris(path, verbose=True):
    cols, rows = read_csv_rows(path)
    if verbose:
        print(f"{path.name}: columns {cols}, {len(rows)} rows")
    X = np.array([[float(r[c]) for c in FEATURES] for r in rows])
    species = np.array([r[LABEL] for r in rows])
    return X, species


def zscore(X):
    """Z-score every column with the sample SD (ddof=1, like R's scale())."""
    mean = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    return (X - mean) / sd, mean, sd


# ---------------------------------------------------------------- SOM parts
def decay_schedules(n_steps):
    """Exponential decay for BOTH alpha and sigma:
    p(t) = p_start * (p_end / p_start) ** (t / (n_steps - 1)), t = 0..n_steps-1,
    so the first step uses p_start and the last step uses p_end exactly."""
    frac = np.arange(n_steps) / (n_steps - 1)
    alpha = ALPHA_START * (ALPHA_END / ALPHA_START) ** frac
    sigma = SIGMA_START * (SIGMA_END / SIGMA_START) ** frac
    return alpha, sigma


def grid_positions(n_rows, n_cols):
    """(n_nodes, 2) integer array of (row, col); node k = row * n_cols + col."""
    rows, cols = np.divmod(np.arange(n_rows * n_cols), n_cols)
    return np.column_stack([rows, cols])


def train_fast(Z, W0, order, alpha, sigma, pos, snapshot_steps=()):
    """NumPy SOM: one sample per step, all nodes updated at once.
    order[t] = data row used at step t. Returns final weights, the BMU of
    every step and copies of the weights after t steps for t in snapshot_steps."""
    W = W0.copy()                                                     # (nodes, features)
    d2_grid = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(axis=2).astype(float)
    assert d2_grid.shape == (len(W), len(W))                          # (nodes, nodes)
    bmus = np.empty(len(order), dtype=np.int64)
    snaps = {}
    for t, i in enumerate(order):
        if t in snapshot_steps:
            snaps[t] = W.copy()
        x = Z[i]                                                      # (features,)
        b = int(np.argmin(((W - x) ** 2).sum(axis=1)))                # BMU; first node wins ties
        h = np.exp(-d2_grid[b] / (2.0 * sigma[t] ** 2))               # (nodes,) Gaussian neighbourhood
        W += (alpha[t] * h)[:, None] * (x - W)                        # (nodes, features)
        bmus[t] = b
    if len(order) in snapshot_steps:
        snaps[len(order)] = W.copy()
    return W, bmus, snaps


def train_reference(Z, W0, order, alpha, sigma, n_rows, n_cols):
    """Plain-loop SOM: the obviously-correct BMU search and update step.
    Same start weights, same sample order, same alpha and sigma per step."""
    n_nodes, n_feat = len(W0), len(W0[0])
    W = [[float(v) for v in node] for node in W0]
    data = [[float(v) for v in row] for row in Z]
    bmus = []
    for t in range(len(order)):
        x = data[int(order[t])]
        a, s = float(alpha[t]), float(sigma[t])
        # BMU search: smallest squared Euclidean distance (first node wins ties)
        best_k, best_d = -1, math.inf
        for k in range(n_nodes):
            d = 0.0
            for j in range(n_feat):
                diff = x[j] - W[k][j]
                d += diff * diff
            if d < best_d:
                best_k, best_d = k, d
        b_row, b_col = divmod(best_k, n_cols)
        # update: w_k += alpha * h_k * (x - w_k), h_k = exp(-d2 / (2 sigma^2))
        for k in range(n_nodes):
            k_row, k_col = divmod(k, n_cols)
            d2 = (k_row - b_row) ** 2 + (k_col - b_col) ** 2
            h = math.exp(-d2 / (2.0 * s * s))
            for j in range(n_feat):
                W[k][j] += a * h * (x[j] - W[k][j])
        bmus.append(best_k)
    return np.array(W), np.array(bmus)


def neighbours8(a, b, n_cols):
    """True if grid nodes a and b touch (side or corner = the 8 neighbours)."""
    ra, ca = divmod(int(a), n_cols)
    rb, cb = divmod(int(b), n_cols)
    return max(abs(ra - rb), abs(ca - cb)) == 1


def som_metrics(Z, W, labels, n_cols):
    """Quantisation error, topographic error (8 neighbours), nodes used, purity."""
    dist = np.sqrt(((Z[:, None, :] - W[None, :, :]) ** 2).sum(axis=2))   # (samples, nodes)
    assert dist.shape == (len(Z), len(W))
    rank = np.argsort(dist, axis=1, kind="stable")       # nearest node first; ties -> lower index
    bmu, second = rank[:, 0], rank[:, 1]
    bmu_dist = dist[np.arange(len(Z)), bmu]
    topo_err = np.array([not neighbours8(b, s, n_cols) for b, s in zip(bmu, second)])
    used = np.unique(bmu)
    majority = 0                                         # samples in their node's majority species
    for k in used:
        _, counts = np.unique(labels[bmu == k], return_counts=True)
        majority += counts.max()
    return dict(qe=float(bmu_dist.mean()), te=float(topo_err.mean()), n_used=len(used),
                purity=majority / len(Z), bmu=bmu, second=second,
                bmu_dist=bmu_dist, topo_err=topo_err)


def u_matrix(W, n_rows, n_cols):
    """Mean Euclidean distance (all features) from each node's weights to the
    weights of its 8 grid neighbours (3 at corners, 5 on edges).
    Returns shape (n_rows, n_cols) indexed [row, col]."""
    U = np.zeros((n_rows, n_cols))
    for r in range(n_rows):
        for c in range(n_cols):
            d = [np.linalg.norm(W[r * n_cols + c] - W[rr * n_cols + cc])
                 for rr in range(r - 1, r + 2) for cc in range(c - 1, c + 2)
                 if (rr, cc) != (r, c) and 0 <= rr < n_rows and 0 <= cc < n_cols]
            U[r, c] = np.mean(d)
    return U


# --------------------------------------------------- tiny known-answer tests
def self_tests():
    # 1) one update worked out by hand: 1 x 2 map, 1 feature, x = 0.2
    #    BMU = node 0. h = [1, exp(-1/2)].  w0 = 0 + 0.5*1*0.2 = 0.1
    #    w1 = 1 + 0.5*0.60653066*(0.2 - 1) = 0.75738774
    W0, Zt = np.array([[0.0], [1.0]]), np.array([[0.2]])
    a, s, o = np.array([0.5]), np.array([1.0]), np.array([0])
    Wf, bf, _ = train_fast(Zt, W0, o, a, s, grid_positions(1, 2))
    Wr, br = train_reference(Zt, W0, o, a, s, 1, 2)
    hand = np.array([[0.1], [0.75738774]])
    assert bf.tolist() == br.tolist() == [0]
    assert np.allclose(Wf, hand, atol=1e-8) and np.allclose(Wr, hand, atol=1e-8)
    # 2) grid positions: node 9 = (row 1, col 1); node 39 = (row 4, col 7)
    pos = grid_positions(N_ROWS, N_COLS)
    assert tuple(pos[9]) == (1, 1) and tuple(pos[39]) == (4, 7)
    # 3) metrics on a 2 x 3 map, 1 feature (answers worked out by hand)
    #    node:  0:(0,0) 1:(0,1) 2:(0,2) 3:(1,0) 4:(1,1) 5:(1,2)
    Wm = np.array([[0.0], [10.0], [1.0], [20.0], [3.0], [30.0]])
    Zm = np.array([[0.4], [2.6], [9.0], [0.45]])
    lab = np.array(["a", "a", "b", "b"])
    m = som_metrics(Zm, Wm, lab, n_cols=3)
    # x=0.4 : BMU 0 (0,0), 2nd 2 (0,2): two columns apart -> error
    # x=2.6 : BMU 4 (1,1), 2nd 2 (0,2): diagonal          -> ok
    # x=9.0 : BMU 1 (0,1), 2nd 4 (1,1): directly above    -> ok
    # x=0.45: BMU 0 (0,0), 2nd 2 (0,2)                    -> error
    assert m["bmu"].tolist() == [0, 4, 1, 0] and m["second"].tolist() == [2, 2, 4, 2]
    assert m["topo_err"].tolist() == [True, False, False, True]
    assert math.isclose(m["qe"], (0.4 + 0.4 + 1.0 + 0.45) / 4)
    assert m["te"] == 0.5 and m["n_used"] == 3
    assert math.isclose(m["purity"], 3 / 4)      # node 0 holds one 'a' and one 'b'
    # 4) U-matrix on a 2 x 2 map with 1 feature: weights 0, 1 / 3, 7
    #    node 0 neighbours: 1, 3, 7 -> mean 11/3; node 1: |1-0|,|1-3|,|1-7| -> 9/3
    U = u_matrix(np.array([[0.0], [1.0], [3.0], [7.0]]), 2, 2)
    assert np.allclose(U, [[11 / 3, 9 / 3], [(3 + 2 + 4) / 3, (7 + 6 + 4) / 3]])
    print("Self-tests on tiny hand-worked examples: PASS (update step, grid index, metrics, U-matrix)")


# ------------------------------------------------------------------ helpers
def print_grid(title, G, fmt):
    """Print a (rows, cols) grid with the top line = top row, as in the plots."""
    print(f"{title}  (top line = row {N_ROWS - 1}, bottom line = row 0, like the plots)")
    print("         " + "".join(f"{'col ' + str(c):>7s}" for c in range(N_COLS)))
    for r in range(N_ROWS - 1, -1, -1):
        print(f"  row {r}  " + "".join(fmt.format(v) for v in G[r]))


def reference_check(Z, W0, order, alpha, sigma, pos, W_fast, bmus_fast):
    print("\nReference check: plain-loop version vs NumPy version "
          "(same start weights, same sample order)")
    print("  step  sample  BMU(NumPy)  BMU(loops)  max|W_NumPy - W_loops|")
    ok = True
    for t in range(1, N_DETAIL_STEPS + 1):
        Wf, bf, _ = train_fast(Z, W0, order[:t], alpha, sigma, pos)
        Wr, br = train_reference(Z, W0, order[:t], alpha, sigma, N_ROWS, N_COLS)
        diff = float(np.abs(Wf - Wr).max())
        print(f"  {t:4d}  {order[t - 1] + 1:6d}  {bf[-1]:10d}  {br[-1]:10d}  {diff:12.2e}")
        ok &= bool(np.array_equal(bf, br)) and diff < 1e-12
    t1 = time.perf_counter()
    Wr, br = train_reference(Z, W0, order, alpha, sigma, N_ROWS, N_COLS)
    secs = time.perf_counter() - t1
    same = int((br == bmus_fast).sum())
    diff = float(np.abs(W_fast - Wr).max())
    print(f"  all {len(order)} steps: same BMU in {same}/{len(order)} steps, "
          f"max weight difference {diff:.2e} (loop version took {secs:.1f} s)")
    ok &= same == len(order) and diff < 1e-9
    print("  Reference check:", "PASS" if ok else "FAIL")
    return ok


def save_csvs(species, m, W):
    a_cols = ["sample", "species", "node", "row", "col", "bmu_dist", "second_node", "topo_error"]
    with open(HERE / "node_assignments.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(a_cols)
        for i in range(len(species)):
            b = int(m["bmu"][i])
            w.writerow([i + 1, species[i], b, b // N_COLS, b % N_COLS,
                        float(m["bmu_dist"][i]), int(m["second"][i]), int(m["topo_err"][i])])
    w_cols = ["node", "row", "col"] + [f + "_z" for f in FEATURES]
    with open(HERE / "som_weights.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(w_cols)
        for k in range(len(W)):
            w.writerow([k, k // N_COLS, k % N_COLS] + [float(v) for v in W[k]])
    print("\nSaved node_assignments.csv, columns:", a_cols)
    print("Saved som_weights.csv, columns:", w_cols, "(weights in z-score units)")


# -------------------------------------------------------------------- plots
def style_grid_axes(ax, title):
    """Same orientation and numbering in every panel: x = column, y = row,
    row 0 at the bottom, one unit per node."""
    ax.set_xlim(EXTENT[0], EXTENT[1])
    ax.set_ylim(EXTENT[2], EXTENT[3])
    ax.set_xticks(range(N_COLS))
    ax.set_yticks(range(N_ROWS))
    ax.set_xlabel("grid column (x)")
    ax.set_ylabel("grid row (y)")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)


def new_figure(n_panels):
    """Figure with n_panels side by side, each axes at the same place in its panel."""
    import matplotlib.pyplot as plt
    fig_w = n_panels * PANEL_W
    fig = plt.figure(figsize=(fig_w, PANEL_H))
    axes = [fig.add_axes(((i * PANEL_W + AX_LEFT) / fig_w, AX_BOTTOM / PANEL_H,
                          AX_W / fig_w, AX_H / PANEL_H)) for i in range(n_panels)]
    return fig, axes


def below_axes(fig, ax, width_frac, height_in):
    """Rectangle (figure fractions) centred under ax, in the colorbar/legend row."""
    fig_w, fig_h = fig.get_size_inches()
    pos = ax.get_position()
    w = width_frac * AX_W
    x0 = (pos.x0 + pos.width / 2) * fig_w - w / 2
    return (x0 / fig_w, BELOW_Y / fig_h, w / fig_w, height_in / fig_h)


def draw_heatmap(fig, ax, G, cmap, title, cbar_label):
    im = ax.imshow(G, origin="lower", extent=EXTENT, cmap=cmap, interpolation="nearest")
    style_grid_axes(ax, title)
    cax = fig.add_axes(below_axes(fig, ax, 0.8, 0.12), label="colorbar")
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(cbar_label, fontsize=9)


def jitter_in_cells(s_row, s_col, rng):
    """Random jitter (uniform, up to +-JITTER cells) inside each sample's node cell.
    A point is redrawn while it is closer than MIN_GAP cells to a point already
    placed in the same cell, so no marker can hide another one."""
    xy = np.empty((len(s_row), 2))
    cell = s_row * N_COLS + s_col
    for k in np.unique(cell):
        placed = []
        for i in np.flatnonzero(cell == k):
            for _ in range(10_000):
                p = rng.uniform(-JITTER, JITTER, size=2)
                if all(math.hypot(*(p - q)) >= MIN_GAP for q in placed):
                    break
            else:
                raise RuntimeError(f"could not place {len(placed) + 1} points in node {k}")
            placed.append(p)
            xy[i] = (s_col[i] + p[0], s_row[i] + p[1])
    return xy[:, 0], xy[:, 1]


def draw_samples(ax, xs, ys, sp):
    for x in np.arange(EXTENT[0], EXTENT[1] + 0.01, 1.0):      # hairline node borders
        ax.axvline(x, color="#d9d9d9", lw=0.6, zorder=0)
    for y in np.arange(EXTENT[2], EXTENT[3] + 0.01, 1.0):
        ax.axhline(y, color="#d9d9d9", lw=0.6, zorder=0)
    for name, (color, marker, _) in SPECIES_STYLE.items():
        sel = sp == name
        ax.scatter(xs[sel], ys[sel], s=36, c=color, marker=marker, edgecolors="white",
                   linewidths=0.8, label=f"{name} (n={sel.sum()})", zorder=2)
    style_grid_axes(ax, "Samples on the grid (jittered inside their node)")


def add_species_legend(fig, ax):
    """Legend under the samples axes, in the same row as the colorbars (outside the data)."""
    fig.legend(*ax.get_legend_handles_labels(), loc="center",
               bbox_to_anchor=below_axes(fig, ax, 1.0, 0.12), ncol=3, frameon=False,
               fontsize=9, handletextpad=0.3, columnspacing=1.2)


def layout_ok(fig):
    """True if every title, axis label, tick label and legend lies inside the image,
    and no two of (titles, axis labels, legends, colorbars) overlap."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    items = list(fig.legends)
    for ax in fig.axes:                                    # includes the colorbar axes
        items += [ax.title, ax.xaxis.label, ax.yaxis.label]
        items += ax.get_xticklabels() + ax.get_yticklabels()
    for it in items:
        if not it.get_visible() or (hasattr(it, "get_text") and not it.get_text()):
            continue
        bb = it.get_window_extent(rend)
        if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > fig.bbox.width + 0.5 or bb.y1 > fig.bbox.height + 0.5:
            print(f"    OUTSIDE the image: {it}")
            return False
    boxes = [(f"legend {i}", lg.get_window_extent(rend)) for i, lg in enumerate(fig.legends)]
    for ax in fig.axes:
        if ax.get_label() == "colorbar":
            boxes.append(("colorbar", ax.get_window_extent(rend)))
        for t in (ax.title, ax.xaxis.label, ax.yaxis.label):
            if t.get_text():
                boxes.append((repr(t.get_text()), t.get_window_extent(rend)))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                print(f"    OVERLAP: {boxes[i][0]} and {boxes[j][0]}")
                return False
    return True


def make_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("\nPlotting from the saved files")
    w_cols, w_rows = read_csv_rows(HERE / "som_weights.csv")
    print("  som_weights.csv columns:", w_cols)
    a_cols, a_rows = read_csv_rows(HERE / "node_assignments.csv")
    print("  node_assignments.csv columns:", a_cols)

    weight_cols = [c for c in w_cols if c.endswith("_z")]
    W = np.array([[float(r[c]) for c in weight_cols] for r in w_rows])      # (40, 4)
    node = np.array([int(r["node"]) for r in w_rows])
    node_rc = np.array([int(r["row"]) * N_COLS + int(r["col"]) for r in w_rows])
    assert W.shape == (N_NODES, 4)
    assert np.array_equal(node, np.arange(N_NODES)) and np.array_equal(node, node_rc)
    U = u_matrix(W, N_ROWS, N_COLS)                                          # (5, 8)
    print(f"  U-matrix from all {len(weight_cols)} weight columns {weight_cols}: "
          f"W {W.shape} -> U {U.shape}")

    comp_col = COMPONENT + "_z"
    j = weight_cols.index(comp_col)
    X, _ = load_iris(HERE / "iris.csv", verbose=False)
    f = FEATURES.index(COMPONENT)
    mu, sd = X[:, f].mean(), X[:, f].std(ddof=1)
    comp_cm = (W[:, j] * sd + mu).reshape(N_ROWS, N_COLS)                    # (5, 8)
    print(f"  Component plane: column '{comp_col}' (weight column {j} of 0..3), "
          f"shown in cm as z * {sd:.4f} + {mu:.4f}; range {comp_cm.min():.2f} to {comp_cm.max():.2f} cm")

    sp = np.array([r["species"] for r in a_rows])
    s_row = np.array([int(r["row"]) for r in a_rows])
    s_col = np.array([int(r["col"]) for r in a_rows])
    xs, ys = jitter_in_cells(s_row, s_col, np.random.default_rng(SEED + 1))
    inside = (xs > EXTENT[0]) & (xs < EXTENT[1]) & (ys > EXTENT[2]) & (ys < EXTENT[3])
    same_cell = (np.rint(xs) == s_col) & (np.rint(ys) == s_row)
    gap = np.hypot(xs[:, None] - xs[None, :], ys[:, None] - ys[None, :])     # (150, 150)
    np.fill_diagonal(gap, np.inf)
    px_cell = AX_W / N_COLS * 100                                            # pixels per cell at dpi 100
    print(f"  Samples plotted: {len(xs)} ({', '.join(f'{n} {int((sp == n).sum())}' for n in SPECIES_STYLE)}); "
          f"inside the axes: {inside.sum()}; still inside their own node cell: {same_cell.sum()}; "
          f"closest two markers {gap.min():.3f} cells = {gap.min() * px_cell:.1f} px apart "
          f"(marker {MARKER_PX:.1f} px wide)")
    assert inside.all() and same_cell.all() and gap.min() * px_cell > MARKER_PX

    # panels must agree with each other: Petal.Length weight at each sample's node
    node_of_sample = s_row * N_COLS + s_col
    for n in SPECIES_STYLE:
        sel = sp == n
        print(f"    {n:10s}: mean Petal.Length weight at its nodes {comp_cm.ravel()[node_of_sample[sel]].mean():.2f} cm, "
              f"real mean {X[sel, f].mean():.2f} cm")

    titles = ("U-matrix: mean distance to 8 neighbours (all 4 features)",
              f"Component plane: {COMPONENT}")
    labels = ("distance between weight vectors (z-score units)", f"{COMPONENT} weight (cm)")
    panels = {
        "som_umatrix.png": lambda fig, ax: draw_heatmap(fig, ax, U, "Blues", titles[0], labels[0]),
        "som_samples.png": lambda fig, ax: draw_samples(ax, xs, ys, sp),
        f"som_component_{COMPONENT}.png": lambda fig, ax: draw_heatmap(fig, ax, comp_cm, "Oranges",
                                                                       titles[1], labels[1]),
    }
    all_inside = True
    for name, draw in panels.items():                      # one small PNG per panel
        fig, (ax,) = new_figure(1)
        draw(fig, ax)
        if name == "som_samples.png":
            add_species_legend(fig, ax)
        all_inside &= layout_ok(fig)
        fig.savefig(HERE / name, dpi=100)
        plt.close(fig)
    fig, axes = new_figure(3)                              # all three side by side
    for ax, draw in zip(axes, panels.values()):
        draw(fig, ax)
    add_species_legend(fig, axes[1])                       # samples = middle panel
    all_inside &= layout_ok(fig)
    fig.savefig(HERE / "som_plots.png", dpi=100)
    fig.savefig(HERE / "som_plots_preview.png", dpi=40)
    plt.close(fig)
    print("  Saved:", ", ".join(list(panels) + ["som_plots.png", "som_plots_preview.png"]))
    print("  Layout check (all text inside the images, no overlaps):", "PASS" if all_inside else "FAIL")

    make_html(U, comp_cm, xs, ys, sp, a_rows, titles, labels)
    return U


def make_html(U, comp_cm, xs, ys, sp, a_rows, titles, labels):
    """Interactive version of the same three panels (hover shows the numbers)."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("  Plotly not available: skipped som_explore.html")
        return
    import matplotlib

    def scale(name):           # same colours as the matplotlib PNGs
        cmap = matplotlib.colormaps[name]
        return [[v, matplotlib.colors.to_hex(cmap(v))] for v in np.linspace(0, 1, 11)]

    cols, rows = list(range(N_COLS)), list(range(N_ROWS))
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.06,
                        subplot_titles=(titles[0], "Samples on the grid (jittered inside their node)",
                                        titles[1]))
    bar = dict(orientation="h", y=-0.28, yanchor="top", len=0.27, thickness=12)
    fig.add_trace(go.Heatmap(z=U, x=cols, y=rows, colorscale=scale("Blues"),
                             colorbar={**bar, "x": 0.147, "title": dict(text=labels[0], side="top")},
                             hovertemplate="col %{x}, row %{y}<br>U = %{z:.3f}<extra></extra>"),
                  row=1, col=1)
    for name, (color, _, symbol) in SPECIES_STYLE.items():
        idx = np.flatnonzero(sp == name)
        custom = [[a_rows[i]["sample"], name, a_rows[i]["node"], a_rows[i]["row"], a_rows[i]["col"],
                   float(a_rows[i]["bmu_dist"]), "yes" if a_rows[i]["topo_error"] == "1" else "no"]
                  for i in idx]
        fig.add_trace(go.Scatter(
            x=xs[idx], y=ys[idx], mode="markers", name=name, customdata=custom,
            marker=dict(color=color, symbol=symbol, size=9, line=dict(color="white", width=1)),
            hovertemplate=("sample %{customdata[0]} (%{customdata[1]})<br>node %{customdata[2]} "
                           "(row %{customdata[3]}, col %{customdata[4]})<br>distance to BMU "
                           "%{customdata[5]:.3f}<br>topographic error: %{customdata[6]}<extra></extra>")),
            row=1, col=2)
    fig.add_trace(go.Heatmap(z=comp_cm, x=cols, y=rows, colorscale=scale("Oranges"),
                             colorbar={**bar, "x": 0.853, "title": dict(text=labels[1], side="top")},
                             hovertemplate="col %{x}, row %{y}<br>" + COMPONENT
                                           + " = %{z:.2f} cm<extra></extra>"),
                  row=1, col=3)
    for c in (1, 2, 3):
        fig.update_xaxes(range=list(EXTENT[:2]), dtick=1, title_text="grid column (x)",
                         showgrid=False, zeroline=False, constrain="domain", row=1, col=c)
        fig.update_yaxes(range=list(EXTENT[2:]), dtick=1, title_text="grid row (y)",
                         scaleanchor="x" if c == 1 else f"x{c}", scaleratio=1,
                         showgrid=False, zeroline=False, constrain="domain", row=1, col=c)
    for x in np.arange(EXTENT[0], EXTENT[1] + 0.01, 1.0):
        fig.add_vline(x=x, line=dict(color="#d9d9d9", width=1), row=1, col=2)
    for y in np.arange(EXTENT[2], EXTENT[3] + 0.01, 1.0):
        fig.add_hline(y=y, line=dict(color="#d9d9d9", width=1), row=1, col=2)
    fig.update_layout(template="plotly_white", width=1500, height=560, margin=dict(b=170),
                      legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.28, yanchor="top"))
    fig.update_annotations(font_size=13)
    fig.write_html(HERE / "som_explore.html", include_plotlyjs=True)
    print(f"  Saved: som_explore.html ({len(fig.data)} traces, plotly.js embedded, works offline)")


# --------------------------------------------------------------------- main
def main():
    t_start = time.perf_counter()
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}")
    print(f"Settings: grid {N_COLS} columns x {N_ROWS} rows = {N_NODES} nodes, {N_STEPS} steps, "
          f"alpha {ALPHA_START}->{ALPHA_END}, sigma {SIGMA_START}->{SIGMA_END} "
          f"(both exponential), seed {SEED}\n")
    self_tests()

    # 1. data -------------------------------------------------------------
    X, species = load_iris(HERE / "iris.csv")
    Z, mean, sd = zscore(X)
    print(f"X {X.shape} -> Z {Z.shape}; species counts: "
          + ", ".join(f"{n} {c}" for n, c in zip(*np.unique(species, return_counts=True))))
    print(f"  Z check: largest |column mean| {np.abs(Z.mean(axis=0)).max():.1e}, "
          f"column SDs (ddof=1) {np.round(Z.std(axis=0, ddof=1), 12)}")

    # 2. start weights, sample order, schedules ---------------------------
    rng = np.random.default_rng(SEED)
    init_rows = rng.choice(len(Z), size=N_NODES, replace=False)   # 40 different data rows
    W0 = Z[init_rows].copy()                                      # (40, 4)
    order = rng.integers(0, len(Z), size=N_STEPS)                 # one random row per step
    alpha, sigma = decay_schedules(N_STEPS)
    pos = grid_positions(N_ROWS, N_COLS)                          # (40, 2)
    print(f"W0 {W0.shape} from data rows (1-based) {sorted((init_rows + 1).tolist())[:8]}...; "
          f"order {order.shape}, every row used {np.bincount(order, minlength=len(Z)).min()} "
          f"to {np.bincount(order, minlength=len(Z)).max()} times; pos {pos.shape}")
    ra, rs = alpha[1:] / alpha[:-1], sigma[1:] / sigma[:-1]
    print(f"alpha: first {alpha[0]:.4f}, middle {alpha[N_STEPS // 2]:.4f}, last {alpha[-1]:.4f}; "
          f"step ratio {ra.min():.8f}..{ra.max():.8f} (constant = exponential)")
    print(f"sigma: first {sigma[0]:.4f}, middle {sigma[N_STEPS // 2]:.4f}, last {sigma[-1]:.4f}; "
          f"step ratio {rs.min():.8f}..{rs.max():.8f}")

    # 3. train (NumPy version) --------------------------------------------
    t1 = time.perf_counter()
    W, bmus, snaps = train_fast(Z, W0, order, alpha, sigma, pos, snapshot_steps=CHECKPOINTS)
    print(f"\nTrained NumPy SOM in {time.perf_counter() - t1:.2f} s; W {W.shape}")

    # 4. reference check (plain loops) ------------------------------------
    ref_ok = reference_check(Z, W0, order, alpha, sigma, pos, W, bmus)

    # 5. quality numbers --------------------------------------------------
    m0, m = som_metrics(Z, W0, species, N_COLS), som_metrics(Z, W, species, N_COLS)
    print("\nResults (all distances in z-score units)")
    print(f"  {'':42s}{'start (random rows)':>20s}{'after training':>16s}")
    print(f"  {'quantisation error (mean dist to BMU)':42s}{m0['qe']:20.4f}{m['qe']:16.4f}")
    print(f"  {'topographic error (2nd BMU not 8-nbr)':42s}{m0['te']:20.4f}{m['te']:16.4f}")
    print(f"  {'nodes used (out of 40)':42s}{m0['n_used']:20d}{m['n_used']:16d}")
    print(f"  {'purity against species':42s}{m0['purity']:20.4f}{m['purity']:16.4f}")
    print(f"  -> topographic errors: {int(m['topo_err'].sum())} of {len(Z)} samples; "
          f"purity = {round(m['purity'] * len(Z))} of {len(Z)} samples sit in a node whose majority is their species")
    exact = m0["bmu_dist"] < 1e-12
    print(f"  -> note: at the start {int(exact.sum())} samples ARE a node (distance 0), so the start QE is "
          f"artificially low; for the other {int((~exact).sum())} samples it is {m0['bmu_dist'][~exact].mean():.4f}")
    curve = {t: som_metrics(Z, snaps[t], species, N_COLS) for t in CHECKPOINTS}
    print("  Learning curve:  " + "; ".join(
        f"step {t}: QE {c['qe']:.3f} TE {c['te']:.3f}" for t, c in curve.items()))
    mixed = []
    for k in np.unique(m["bmu"]):
        names, counts = np.unique(species[m["bmu"] == k], return_counts=True)
        if len(names) > 1:
            mixed.append(f"node {k} (row {k // N_COLS}, col {k % N_COLS}): "
                         + ", ".join(f"{n} {c}" for n, c in zip(names, counts)))
    print(f"  Mixed nodes ({len(mixed)}): " + ("; ".join(mixed) if mixed else "none"))
    hits = np.bincount(m["bmu"], minlength=N_NODES).reshape(N_ROWS, N_COLS)
    print_grid("\nSamples per node", hits, "{:7d}")
    U_mem = u_matrix(W, N_ROWS, N_COLS)
    print_grid("U-matrix values", U_mem, "{:7.3f}")

    # 6. save + plot from the saved files ---------------------------------
    save_csvs(species, m, W)
    U_file = make_plots()
    print("  U-matrix from saved CSV equals U-matrix from memory:",
          bool(np.allclose(U_file, U_mem, rtol=0, atol=1e-12)))

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"\nDone in {time.perf_counter() - t_start:.1f} s, peak memory {peak_mb:.0f} MB, "
          f"reference check {'PASS' if ref_ok else 'FAIL'}")
    return 0 if ref_ok else 1


if __name__ == "__main__":
    sys.exit(main())
