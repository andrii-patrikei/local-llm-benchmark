"""Self-Organizing Map on the iris data. NumPy only for the SOM."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure, grid_imshow, jitter_in_cells

SEED = 42
GRID_ROWS, GRID_COLS = 8, 5          # 8 x 5 grid = 8 rows, 5 cols, 40 nodes
STEPS = 10_000

# ---------------- 1. data ----------------
def load_iris(path="iris.csv"):
    rows = np.genfromtxt(path, delimiter=",", skip_header=1,
                         dtype=None, encoding="utf-8")
    feats = np.array([[float(r[i]) for i in range(4)] for r in rows])
    species = np.array([str(r[4]).strip('"') for r in rows])
    return feats, species

X_raw, species = load_iris()
mu = X_raw.mean(axis=0)
sd = X_raw.std(axis=0)                # population sd (ddof=0)
X = (X_raw - mu) / sd
print("data:", X.shape, "column means ~0:", np.allclose(X.mean(0), 0),
      "sds ~1:", np.allclose(X.std(0), 1))

# ---------------- 2. schedules & init ----------------
def schedules(t):
    frac = t / (STEPS - 1)
    alpha = 0.5 * (0.01 / 0.5) ** frac        # 0.5 -> 0.01 exponential
    sigma = 3.0 * (0.5 / 3.0) ** frac         # 3.0 -> 0.5 exponential
    return alpha, sigma

def initial_weights(rng):
    idx = rng.integers(0, X.shape[0], size=GRID_ROWS * GRID_COLS)
    return X[idx].reshape(GRID_ROWS, GRID_COLS, X.shape[1]).copy()

# pre-generate the random sample order once, so both versions see the SAME inputs
rng_order = np.random.default_rng(SEED)
sample_idx = rng_order.integers(0, X.shape[0], size=STEPS)

# neighbour squared distances on the grid (row-major flat indices)
def neighbour_d2():
    r = np.arange(GRID_ROWS)[:, None]
    c = np.arange(GRID_COLS)[None, :]
    dr = r[:, :, None, None] - r[None, None, :, :]
    dc = c[:, :, None, None] - c[None, None, :, :]
    return dr * dr + dc * dc          # shape (8,5,8,5)
ND2 = neighbour_d2().reshape(GRID_ROWS * GRID_COLS, GRID_ROWS * GRID_COLS)

# ---------------- fast (vectorised) versions ----------------
def bmu_fast(W_flat, x):
    d2 = ((W_flat - x) ** 2).sum(axis=1)
    return int(np.argmin(d2))          # first minimum in row-major order

def train_fast(sample_idx, W, n_steps):
    W = W.reshape(GRID_ROWS * GRID_COLS, 4)
    for t in range(n_steps):
        alpha, sigma = schedules(t)
        b = bmu_fast(W, X[sample_idx[t]])
        coef = alpha * np.exp(-ND2[b] / (2.0 * sigma * sigma))
        W += coef[:, None] * (X[sample_idx[t]] - W)
    return W.reshape(GRID_ROWS, GRID_COLS, 4)

# ---------------- reference (plain loops, obviously correct) ----------------
def train_ref(sample_idx, W, n_steps):
    # W: nested list  W[r][c] -> list of 4 floats
    W = [[[float(v) for v in W[r, c]] for c in range(GRID_COLS)]
         for r in range(GRID_ROWS)]
    bmus = []
    for t in range(n_steps):
        alpha, sigma = schedules(t)
        x = X[sample_idx[t]].tolist()
        # BMU: brute-force scan, row-major order, keep strict '<' (first minimum wins)
        best_r, best_c, best_d = 0, 0, None
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                s = sum((W[r][c][k] - x[k]) ** 2 for k in range(4))
                if best_d is None or s < best_d:
                    best_d, best_r, best_c = s, r, c
        bmus.append(best_r * GRID_COLS + best_c)
        # update every node with the Gaussian kernel
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                d2 = (r - best_r) ** 2 + (c - best_c) ** 2
                w = alpha * np.exp(-d2 / (2.0 * sigma * sigma))
                for k in range(4):
                    W[r][c][k] += w * (x[k] - W[r][c][k])
    return W, bmus

# ---------------- 4. reference check on a few steps ----------------
W_init = initial_weights(np.random.default_rng(SEED))
CHECK_STEPS = 100
W_fast = train_fast(sample_idx, W_init.copy(), CHECK_STEPS)
W_ref_nested, bmus_ref = train_ref(sample_idx, W_init.copy(), CHECK_STEPS)
W_ref = np.array(W_ref_nested)
# also recompute the fast BMUs on the same path for BMU comparison
W_tmp = W_init.reshape(40, 4).copy()
bmus_fast = []
for t in range(CHECK_STEPS):
    alpha, sigma = schedules(t)
    b = bmu_fast(W_tmp, X[sample_idx[t]])
    bmus_fast.append(b)
    coef = alpha * np.exp(-ND2[b] / (2.0 * sigma * sigma))
    W_tmp += coef[:, None] * (X[sample_idx[t]] - W_tmp)
print("reference check: max |weight diff| =", np.abs(W_fast - W_ref).max(),
      "| BMU sequences identical:", bmus_fast == bmus_ref)
assert np.allclose(W_fast, W_ref, atol=1e-12) and bmus_fast == bmus_ref

# ---------------- full training (vectorised) ----------------
rng = np.random.default_rng(SEED)
W = initial_weights(rng)
W = train_fast(sample_idx, W, STEPS)

# ---------------- assignments, 2nd-best BMU, metrics ----------------
W_flat = W.reshape(40, 4)
d2 = ((X[:, None, :] - W_flat[None, :, :]) ** 2).sum(axis=2)   # (150, 40)
order = np.argsort(d2, axis=1, kind="stable")                  # first-min rule
bmu = order[:, 0]
second = order[:, 1]
brow, bcol = bmu // GRID_COLS, bmu % GRID_COLS
srow, scol = second // GRID_COLS, second % GRID_COLS
adj8 = (np.abs(brow - srow) <= 1) & (np.abs(bcol - scol) <= 1) & ~((brow == srow) & (bcol == scol))

qe = np.sqrt(d2[np.arange(len(X)), bmu]).mean()
te = 1.0 - adj8.mean()
used = np.unique(bmu)

counts = np.bincount(bmu, minlength=40)
species_names = np.array(sorted(set(species)))
purity_num = 0
for n in used:
    s = species[bmu == n]
    purity_num += np.max(np.bincount(np.searchsorted(species_names, s)))
purity = purity_num / len(X)

print(f"quantisation error (mean BMU distance) = {qe:.4f}")
print(f"topographic error (8-neighbour)        = {te:.4f}")
print(f"nodes used                             = {len(used)} / 40")
print(f"weighted purity vs species             = {purity:.4f}")

# ---------------- 6. save CSVs ----------------
node_assign = np.column_stack([np.arange(len(X)), bmu, brow, bcol, species])
np.savetxt("node_assignments.csv", node_assign, fmt="%s", delimiter=",",
           header="sample_index,bmu_node,bmu_row,bmu_col,species", comments="")
wcol = np.column_stack([np.arange(40),
                        np.arange(40) // GRID_COLS, np.arange(40) % GRID_COLS,
                        W_flat])
np.savetxt("som_weights.csv", wcol, delimiter=",", fmt="%.6f",
           header="node_index,row,col,sepal_length,sepal_width,petal_length,petal_width",
           comments="")
print("node_assignments.csv columns: sample_index,bmu_node,bmu_row,bmu_col,species")
print("som_weights.csv columns:      node_index,row,col,sepal_length,sepal_width,petal_length,petal_width")

# ---------------- plots ----------------
# U-matrix: mean Euclidean distance (all 4 features) to the 8 grid neighbours
U = np.zeros((GRID_ROWS, GRID_COLS))
for r in range(GRID_ROWS):
    for c in range(GRID_COLS):
        dr = np.abs(np.arange(GRID_ROWS) - r) <= 1
        dc = np.abs(np.arange(GRID_COLS) - c) <= 1
        nb = dr[:, None] & dc[None, :]
        nb[r, c] = False
        diffs = np.sqrt(((W[nb] - W[r, c]) ** 2).sum(axis=1))
        U[r, c] = diffs.mean() if diffs.size else 0.0

COMP_COL = 2   # 'Petal.Length' -- the column plotted on the component plane
print("component plane column:", COMP_COL, "->",
      ["sepal_length", "sepal_width", "petal_length", "petal_width"][COMP_COL])

colors = {"setosa": "tab:red", "versicolor": "tab:green", "virginica": "tab:blue"}
markers = {"setosa": "o", "versicolor": "^", "virginica": "s"}

fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
for ax in axes:
    ax.set_xticks(range(GRID_COLS)); ax.set_yticks(range(GRID_ROWS))
    ax.set_xlabel("node column"); ax.set_ylabel("node row")

im0 = grid_imshow(axes[0], U, origin="lower", cmap="viridis")
axes[0].set_title("U-matrix (mean neighbour distance, 4 features)")
fig.colorbar(im0, ax=axes[0], shrink=0.8)

grid_imshow(axes[1], np.zeros((GRID_ROWS, GRID_COLS)), origin="lower",
            cmap="Greys", alpha=0.2)
cells = np.column_stack([bcol, brow])          # (x=col, y=row) as llm_tools expects
pts = jitter_in_cells(cells, np.random.default_rng(SEED + 1))
for sp in species_names:
    m = species == sp
    axes[1].scatter(pts[m, 0], pts[m, 1], c=colors[sp], marker=markers[sp],
                    label=sp, s=28, edgecolors="k", linewidths=0.3)
axes[1].set_title("samples on grid (jittered)")
fig.legend(loc="outside lower center", ncols=3, fontsize=9)

im2 = grid_imshow(axes[2], W[:, :, COMP_COL], origin="lower", cmap="coolwarm")
axes[2].set_title(f"component plane: {['sepal_length','sepal_width','petal_length','petal_width'][COMP_COL]}")
fig.colorbar(im2, ax=axes[2], shrink=0.8)

check_figure(fig)
fig.savefig("som_plots.png", dpi=110)
print("saved som_plots.png")
