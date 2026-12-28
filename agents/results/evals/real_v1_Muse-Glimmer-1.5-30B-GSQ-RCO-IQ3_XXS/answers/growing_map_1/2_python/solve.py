import csv, json, numpy as np

def load():
    with open("digits.csv", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        X = []
        for row in r:
            if not row:
                continue
            X.append([float(v) for v in row[:64]])
    return np.array(X, dtype=np.float64)

X = load()
assert X.shape == (600, 64), X.shape

def initial_weights(n):
    N = n * n
    idx = [ (i * 600) // N for i in range(N) ]
    return X[idx].copy()

def grow(W, n_old, n_new):
    # new node (r,c) gets old node (floor(r/2), floor(c/2))
    rows = np.arange(n_new) // 2
    cols = np.arange(n_new) // 2
    out = np.empty((n_new * n_new, 64), dtype=np.float64)
    for r in range(n_new):
        for c in range(n_new):
            out[r * n_new + c] = W[rows[r] * n_old + cols[c]]
    return out

def train_stage(W, n, R, a, b):
    work = 0
    rows = np.repeat(np.arange(n), n)  # node r
    cols = np.tile(np.arange(n), n)   # node c
    # Precompute? grid coords arrays
    for t in range(R):
        s = a + (b - a) * t / (R - 1) if R > 1 else a
        work += X.shape[0] * W.shape[0]
        # squared distances
        # ||X||^2 + ||W||^2 - 2 X W^T
        d2 = np.sum(X**2, axis=1)[:, None] + np.sum(W**2, axis=1)[None, :] - 2.0 * (X @ W.T)
        winners = np.argmin(d2, axis=1)  # first occurrence = smallest node number
        wr = rows[winners]
        wc = cols[winners]
        # grid distance squared between each node and each picture's winner: N x 600
        dr = rows[:, None] - wr[None, :]
        dc = cols[:, None] - wc[None, :]
        gd2 = dr * dr + dc * dc
        weights = np.exp(-gd2 / (2.0 * s * s))
        denom = np.sum(weights, axis=1)  # N
        W = (weights @ X) / denom[:, None]
    return W, work

def evaluate(W, n):
    d2 = np.sum(X**2, axis=1)[:, None] + np.sum(W**2, axis=1)[None, :] - 2.0 * (X @ W.T)
    winners = np.argmin(d2, axis=1)
    dists = np.sqrt(np.max(d2[np.arange(len(X)), winners], 0.0)) if False else np.sqrt(np.maximum(d2[np.arange(len(X)), winners], 0.0))
    # recompute exact distances for winners to avoid matmul rounding affecting error? Use direct
    # dists from d2 is monotonic; but compute directly for final accuracy
    diff = X - W[winners]
    dists = np.sqrt(np.sum(diff * diff, axis=1))
    error = float(np.mean(dists))
    empty = int(W.shape[0] - len(np.unique(winners)))
    return error, empty

# Normal
W_norm, work_norm = train_stage(initial_weights(16), 16, 40, 8.0, 0.5)
err_norm, empty_norm = evaluate(W_norm, 16)

# Rival
W_rival, work_rival = train_stage(initial_weights(16), 16, 13, 8.0, 0.5)
err_rival, empty_rival = evaluate(W_rival, 16)

# Growing
W, work_grow = train_stage(initial_weights(4), 4, 10, 2.0, 0.5)
W = grow(W, 4, 8)
W, w8 = train_stage(W, 8, 10, 2.0, 0.5)
work_grow += w8
W = grow(W, 8, 16)
W, w16 = train_stage(W, 16, 10, 2.0, 0.5)
work_grow += w16
err_grow, empty_grow = evaluate(W, 16)

results = {
    "work_normal": int(work_norm),
    "work_growing": int(work_grow),
    "work_rival": int(work_rival),
    "error_normal": err_norm,
    "error_growing": err_grow,
    "error_rival": err_rival,
    "empty_normal": empty_norm,
    "empty_growing": empty_grow,
    "empty_rival": empty_rival,
}
with open("results.json", "w") as f:
    json.dump(results, f, indent=2)
print(results)
