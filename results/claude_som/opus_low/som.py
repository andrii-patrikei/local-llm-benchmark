"""SOM on iris. Grid layout: ROWS=8 x COLS=5, node index k = r*COLS + c (row-major).
Plots: row 0 at TOP (imshow origin='upper'), x = column 0..4, y = row 0..7."""
import csv, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROWS, COLS, T, SEED = 8, 5, 10_000, 42
A0, A1, S0, S1 = 0.5, 0.01, 3.0, 0.5

with open("iris.csv", newline="") as f:
    rd = csv.reader(f); header = next(rd); rows = list(rd)
feat = header[:4]
X = np.array([[float(v) for v in r[:4]] for r in rows]); species = np.array([r[4] for r in rows])
X = (X - X.mean(0)) / X.std(0)                       # z-score (population sd)
print("X.shape", X.shape, "means", X.mean(0).round(6), "sds", X.std(0).round(6))
coords = np.array([(r, c) for r in range(ROWS) for c in range(COLS)], float)  # (40,2)

def decay(p0, p1, t):  # exponential: p0 at t=0, p1 at t=T-1
    return p0 * (p1 / p0) ** (t / (T - 1))

# ---- fast (vectorised) step
def step_fast(W, x, a, s):
    bmu = np.argmin(((W - x) ** 2).sum(1))
    d2 = ((coords - coords[bmu]) ** 2).sum(1)
    h = np.exp(-d2 / (2 * s * s))
    W += a * h[:, None] * (x - W)
    return bmu

# ---- reference (plain loops)
def step_ref(W, x, a, s):
    best, bd = 0, float("inf")
    for k in range(len(W)):
        d = sum((W[k][j] - x[j]) ** 2 for j in range(len(x)))
        if d < bd: best, bd = k, d
    br, bc = divmod(best, COLS)
    for k in range(len(W)):
        r, c = divmod(k, COLS)
        h = np.exp(-((r - br) ** 2 + (c - bc) ** 2) / (2 * s * s))
        for j in range(len(x)): W[k][j] += a * h * (x[j] - W[k][j])
    return best

def init_and_order(seed):
    rng = np.random.default_rng(seed)
    W = X[rng.choice(len(X), ROWS * COLS, replace=False)].copy()
    order = rng.integers(0, len(X), T)
    return W, order

# reference check: 200 steps, same start and order
W0, order = init_and_order(SEED)
Wf, Wr = W0.copy(), W0.tolist()
for t in range(200):
    a, s = decay(A0, A1, t), decay(S0, S1, t)
    bf = step_fast(Wf, X[order[t]], a, s); br = step_ref(Wr, list(X[order[t]]), a, s)
    assert bf == br, (t, bf, br)
print("reference check: 200 steps, BMUs identical, max |W diff| =", np.abs(Wf - np.array(Wr)).max())

# full training
W = W0.copy(); print("W.shape", W.shape)
for t in range(T):
    step_fast(W, X[order[t]], decay(A0, A1, t), decay(S0, S1, t))
print(f"final alpha {decay(A0,A1,T-1):.4f} sigma {decay(S0,S1,T-1):.4f}")

D = ((X[:, None, :] - W[None]) ** 2).sum(2); print("D.shape", D.shape)
o = np.argsort(D, 1); bmu, bmu2 = o[:, 0], o[:, 1]
qe = np.sqrt(D[np.arange(len(X)), bmu]).mean()
cheb = np.abs(coords[bmu] - coords[bmu2]).max(1)        # 8-neighbour adjacency
te = (cheb > 1).mean()
used = np.unique(bmu)
pur = sum(np.unique(species[bmu == k], return_counts=True)[1].max() for k in used) / len(X)
print(f"quantisation error {qe:.4f}\ntopographic error (8-nbr) {te:.4f}\nnodes used {len(used)}/40\npurity {pur:.4f}")

with open("node_assignments.csv", "w", newline="") as f:
    w = csv.writer(f); cols = ["sample", "species", "bmu", "row", "col"]; w.writerow(cols)
    for i in range(len(X)): w.writerow([i + 1, species[i], bmu[i], *divmod(int(bmu[i]), COLS)])
print("node_assignments.csv columns:", cols)
with open("som_weights.csv", "w", newline="") as f:
    w = csv.writer(f); cols = ["node", "row", "col"] + feat; w.writerow(cols)
    for k in range(len(W)): w.writerow([k, *divmod(k, COLS), *W[k]])
print("som_weights.csv columns:", cols)

# ---- plots (read back from saved CSV)
with open("som_weights.csv") as f: r = list(csv.DictReader(f))
Wg = np.array([[float(d[c]) for c in feat] for d in r]).reshape(ROWS, COLS, 4)
U = np.zeros((ROWS, COLS))
for i in range(ROWS):
    for j in range(COLS):
        nb = [np.linalg.norm(Wg[i, j] - Wg[a, b]) for a in range(i-1, i+2) for b in range(j-1, j+2)
              if (a, b) != (i, j) and 0 <= a < ROWS and 0 <= b < COLS]
        U[i, j] = np.mean(nb)
comp = feat[2]; print("component plane column:", comp)
fig, ax = plt.subplots(1, 3, figsize=(12, 6.5), constrained_layout=True)
ext = (-0.5, COLS - 0.5, ROWS - 0.5, -0.5)
im = ax[0].imshow(U, cmap="viridis", extent=ext); ax[0].set_title("U-matrix (mean dist., 8 nbrs, 4 features)"); fig.colorbar(im, ax=ax[0], shrink=.7)
im = ax[2].imshow(Wg[:, :, 2], cmap="coolwarm", extent=ext); ax[2].set_title(f"Component plane: {comp} (z)"); fig.colorbar(im, ax=ax[2], shrink=.7)
jr = np.random.default_rng(1)
for sp, m, c in zip(np.unique(species), "os^", ["tab:blue", "tab:orange", "tab:green"]):
    s = species == sp; rr, cc = np.divmod(bmu[s], COLS)
    ax[1].scatter(cc + jr.uniform(-.35, .35, s.sum()), rr + jr.uniform(-.35, .35, s.sum()), marker=m, c=c, s=18, label=sp, alpha=.8)
ax[1].set_xlim(-.5, COLS-.5); ax[1].set_ylim(ROWS-.5, -.5); ax[1].set_aspect("equal"); ax[1].set_title("Samples on grid (jittered)")
ax[1].legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3)
for a in ax:
    a.set_xticks(range(COLS)); a.set_yticks(range(ROWS)); a.set_xlabel("column"); a.set_ylabel("row (0 = top)")
    a.set_xticks(np.arange(-.5, COLS), minor=True); a.set_yticks(np.arange(-.5, ROWS), minor=True); a.grid(which="minor", c="grey", lw=.4)
fig.savefig("som_plots.png", dpi=50)
