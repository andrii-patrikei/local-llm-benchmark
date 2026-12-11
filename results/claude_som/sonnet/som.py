"""SOM on iris. NumPy only for the SOM; csv module reads data; matplotlib/plotly plot.
Layout: grid is W=8 columns (x, 0..7) by H=5 rows (y, 0..4). node index = row*W + col.
All plots: origin lower-left, x = column, y = row (y grows upward)."""
import csv, sys
import numpy as np

W, H, STEPS, SEED = 8, 5, 10000, 42
A0, A1, S0, S1 = 0.5, 0.01, 3.0, 0.5
FEATS = ["Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width"]

def load(path="iris.csv"):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(r[k]) for k in FEATS] for r in rows])
    sp = np.array([r["Species"] for r in rows])
    return X, sp

def decay(v0, v1, t, T):
    # exponential decay v0 -> v1; reading: value hits v1 exactly at the last step (t = T-1)
    return v0 * (v1 / v0) ** (t / (T - 1))

# grid coordinates of each node: (col, row)
GX = np.array([n % W for n in range(W * H)], float)
GY = np.array([n // W for n in range(W * H)], float)

def init_weights(X, rng):
    return X[rng.choice(len(X), W * H, replace=False)].copy()

# ---------- fast (vectorised) ----------
def bmu_fast(w, x):
    return int(np.argmin(((w - x) ** 2).sum(1)))

def update_fast(w, x, b, alpha, sigma):
    d2 = (GX - GX[b]) ** 2 + (GY - GY[b]) ** 2
    h = np.exp(-d2 / (2 * sigma ** 2))
    w += alpha * h[:, None] * (x - w)

def train_fast(X, w0, order, T=STEPS):
    w = w0.copy()
    for t in range(len(order)):
        x = X[order[t]]
        update_fast(w, x, bmu_fast(w, x), decay(A0, A1, t, T), decay(S0, S1, t, T))
    return w

# ---------- reference (plain Python loops) ----------
def bmu_ref(w, x):
    best, bd = 0, float("inf")
    for n in range(len(w)):
        d = 0.0
        for k in range(len(x)):
            d += (w[n][k] - x[k]) ** 2
        if d < bd:
            bd, best = d, n
    return best

def train_ref(X, w0, order, T=STEPS):
    import math
    w = [list(map(float, r)) for r in w0]
    for t in range(len(order)):
        x = [float(v) for v in X[order[t]]]
        alpha = A0 * (A1 / A0) ** (t / (T - 1))
        sigma = S0 * (S1 / S0) ** (t / (T - 1))
        b = bmu_ref(w, x)
        for n in range(W * H):
            d2 = ((n % W) - (b % W)) ** 2 + ((n // W) - (b // W)) ** 2
            h = math.exp(-d2 / (2 * sigma * sigma))
            for k in range(len(x)):
                w[n][k] += alpha * h * (x[k] - w[n][k])
    return np.array(w)

# ---------- metrics ----------
def two_bmus(w, X):
    d = ((X[:, None, :] - w[None, :, :]) ** 2).sum(2)  # (N, 40)
    o = np.argsort(d, axis=1)
    return o[:, 0], o[:, 1], d

def metrics(w, X, sp):
    b1, b2, d = two_bmus(w, X)
    qe = np.sqrt(d[np.arange(len(X)), b1]).mean()
    # topographic error, 8-neighbourhood: BMU1 and BMU2 must be within Chebyshev distance 1
    cheb = np.maximum(abs(GX[b1] - GX[b2]), abs(GY[b1] - GY[b2]))
    te = (cheb > 1).mean()
    used = len(np.unique(b1))
    maj = 0
    for n in np.unique(b1):
        _, c = np.unique(sp[b1 == n], return_counts=True)
        maj += c.max()
    return qe, te, used, maj / len(X), b1

def umatrix(w):
    U = np.zeros((H, W))
    for r in range(H):
        for c in range(W):
            ds = [np.linalg.norm(w[r*W+c] - w[rr*W+cc])
                  for rr in range(max(0, r-1), min(H, r+2))
                  for cc in range(max(0, c-1), min(W, c+2)) if (rr, cc) != (r, c)]
            U[r, c] = np.mean(ds)
    return U

if __name__ == "__main__":
    X, sp = load()
    print("raw shape", X.shape, "species", dict(zip(*np.unique(sp, return_counts=True))))
    Xz = (X - X.mean(0)) / X.std(0, ddof=0)   # z-score, population std
    print("z mean", Xz.mean(0).round(6), "std", Xz.std(0).round(6))
    rng = np.random.default_rng(SEED)
    w0 = init_weights(Xz, rng)
    order = rng.integers(0, len(Xz), STEPS)    # ONE random sample per step
    print("w0", w0.shape, "order", order.shape)

    # reference check: a few steps, then the full run
    for n in (1, 5, 50):
        a = train_fast(Xz, w0, order[:n]); b = train_ref(Xz, w0, order[:n])
        print(f"first {n:3d} steps: max|fast-ref| = {np.abs(a-b).max():.3e}")
    w = train_fast(Xz, w0, order)
    wr = train_ref(Xz, w0, order)
    diff = np.abs(w - wr).max()
    print(f"full {STEPS} steps: max|fast-ref| = {diff:.3e}"); assert diff < 1e-9
    # tiny known example: 1 BMU search by hand
    print("BMU check fast==ref on all samples:",
          all(bmu_fast(w, x) == bmu_ref(w.tolist(), x.tolist()) for x in Xz))

    qe, te, used, pur, b1 = metrics(w, Xz, sp)
    qe0 = metrics(w0, Xz, sp)[0]
    print(f"quantisation error (z units): {qe:.4f}  (untrained init: {qe0:.4f})")
    print(f"topographic error (8-nb): {te:.4f}")
    print(f"nodes used: {used} / {W*H}")
    print(f"purity: {pur:.4f}")

    # CSV outputs (written with csv module)
    with open("node_assignments.csv", "w", newline="") as f:
        cw = csv.writer(f); head = ["sample", "species", "node", "col", "row"]; cw.writerow(head)
        for i in range(len(Xz)):
            cw.writerow([i, sp[i], int(b1[i]), int(b1[i] % W), int(b1[i] // W)])
    print("node_assignments.csv columns:", head)
    with open("som_weights.csv", "w", newline="") as f:
        cw = csv.writer(f); head2 = ["node", "col", "row"] + [k + "_z" for k in FEATS]; cw.writerow(head2)
        for n in range(W * H):
            cw.writerow([n, n % W, n // W] + [f"{v:.8f}" for v in w[n]])
    print("som_weights.csv columns:", head2)

    # plots
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    U = umatrix(w)
    comp_col = "Petal.Length_z"; ci = head2.index(comp_col) - 3
    print("component plane plotted:", comp_col, "(weights column index", ci, ")")
    CP = w[:, ci].reshape(H, W)
    jr = np.random.default_rng(SEED + 1)
    jit = jr.uniform(-0.3, 0.3, (len(Xz), 2))
    style = {"setosa": ("#1f77b4", "o"), "versicolor": ("#ff7f0e", "s"), "virginica": ("#2ca02c", "^")}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    ext = (-0.5, W - 0.5, -0.5, H - 0.5)
    for a, M, ttl in ((ax[0], U, "U-matrix (4 features, 8-nb mean dist)"), (ax[2], CP, f"Component plane: {comp_col}")):
        im = a.imshow(M, origin="lower", extent=ext, cmap="viridis", aspect="equal")
        fig.colorbar(im, ax=a, shrink=0.8); a.set_title(ttl, fontsize=10)
    ax[1].imshow(U, origin="lower", extent=ext, cmap="Greys", alpha=0.25, aspect="equal")
    for s, (c, m) in style.items():
        i = sp == s
        ax[1].scatter(GX[b1[i]] + jit[i, 0], GY[b1[i]] + jit[i, 1], c=c, marker=m, s=22, alpha=0.8, label=s)
    ax[1].set_title("Samples on grid (jittered)", fontsize=10)
    ax[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False) if False else None
    for a in ax:
        a.set_xticks(range(W)); a.set_yticks(range(H)); a.set_xlabel("column (x)"); a.set_ylabel("row (y, up)")
    h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    fig.savefig("som_plots.png", dpi=80)
    print("saved som_plots.png", fig.get_size_inches() * 80)

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    pf = make_subplots(rows=1, cols=3, subplot_titles=("U-matrix", "Samples", comp_col))
    pf.add_heatmap(z=U, x=list(range(W)), y=list(range(H)), colorscale="Viridis", showscale=False, row=1, col=1)
    for s, (c, m) in style.items():
        i = sp == s
        pf.add_scatter(x=GX[b1[i]] + jit[i, 0], y=GY[b1[i]] + jit[i, 1], mode="markers", name=s,
                       marker=dict(color=c, symbol={"o": "circle", "s": "square", "^": "triangle-up"}[m]), row=1, col=2)
    pf.add_heatmap(z=CP, x=list(range(W)), y=list(range(H)), colorscale="Viridis", showscale=False, row=1, col=3)
    pf.write_html("som_plots.html", include_plotlyjs=True)
    print("saved som_plots.html")
