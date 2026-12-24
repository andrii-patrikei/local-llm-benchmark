"""Self-organizing map for the iris data, plain-loop and fast version."""
import csv
import json
import math

import numpy as np

ROWS, COLS = 8, 5
NNODES = ROWS * COLS
STEPS = 10000


def read_iris():
    with open("iris.csv", newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    assert header[:4] == ["Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width"]
    X = np.array([[float(r[i]) for i in range(4)] for r in rows[1:]], dtype=np.float64)
    species = [r[4] for r in rows[1:]]
    return X, species


def zscore(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)  # population standard deviation, divide by n
    return (X - mu) / sd


def read_indices(path, count):
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r)
        out = [int(row[0]) for row in r if row]
    assert len(out) == count, (path, len(out))
    return out


def grid_distance(k, b):
    dr = (k // COLS) - (b // COLS)
    dc = (k % COLS) - (b % COLS)
    return dr * dr + dc * dc


def train_simple(Z, start, order):
    """Plain Python loops, no NumPy for the training itself."""
    w = [[Z[start[k], j] for j in range(4)] for k in range(NNODES)]
    n4 = len(Z)
    ratio_a = 0.01 / 0.5
    ratio_s = 0.5 / 3.0
    for t in range(STEPS):
        x = [Z[order[t], j] for j in range(4)]
        # best node: smallest squared Euclidean distance, ties -> lower number
        b = 0
        bestd = None
        for k in range(NNODES):
            d = 0.0
            wk = w[k]
            for j in range(4):
                diff = x[j] - wk[j]
                d += diff * diff
            if bestd is None or d < bestd:
                bestd = d
                b = k
        alpha = 0.5 * ratio_a ** (t / (STEPS - 1))
        sigma = 3.0 * ratio_s ** (t / (STEPS - 1))
        two_sigma_sq = 2.0 * sigma * sigma
        brow = b // COLS
        bcol = b % COLS
        for k in range(NNODES):
            dr = (k // COLS) - brow
            dc = (k % COLS) - bcol
            d2 = dr * dr + dc * dc
            h = alpha * math.exp(-d2 / two_sigma_sq)
            wk = w[k]
            for j in range(4):
                wk[j] += h * (x[j] - wk[j])
    return w


def train_fast(Z, start, order):
    """Vectorised NumPy version."""
    w = Z[start].copy()
    ratio_a = 0.01 / 0.5
    ratio_s = 0.5 / 3.0
    node = np.array([[k // COLS, k % COLS] for k in range(NNODES)], dtype=np.float64)
    for t in range(STEPS):
        x = Z[order[t]]
        d2 = ((w - x) ** 2).sum(axis=1)
        b = int(np.argmin(d2))  # first minimum = lowest node number on ties
        alpha = 0.5 * ratio_a ** (t / (STEPS - 1))
        sigma = 3.0 * ratio_s ** (t / (STEPS - 1))
        g2 = ((node - node[b]) ** 2).sum(axis=1)
        h = alpha * np.exp(-g2 / (2.0 * sigma * sigma))
        w += h[:, None] * (x - w)
    return w


def main():
    X, species = read_iris()
    Z = zscore(X)
    start = read_indices("start.csv", 40)
    order = read_indices("order.csv", 10000)
    assert all(0 <= i < len(Z) for i in start)
    assert all(0 <= i < len(Z) for i in order)

    w_simple = np.array(train_simple(Z, start, order), dtype=np.float64)
    w_fast = np.array(train_fast(Z, start, order), dtype=np.float64)

    # the fast version is the reference for the written output
    W = w_fast
    max_diff = float(np.abs(w_simple - w_fast).max())

    with open("weights.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["node", "row", "col", "w1", "w2", "w3", "w4"])
        for k in range(NNODES):
            wr.writerow([k, k // COLS, k % COLS] +
                        ["%.15g" % W[k, j] for j in range(4)])

    # best and second best node of every flower
    d2 = ((Z[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)
    order_idx = np.argsort(d2, axis=1, kind="stable")  # stable: ties by node number
    best = order_idx[:, 0].astype(int)
    second = order_idx[:, 1].astype(int)

    with open("nodes.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["flower", "node"])
        for i in range(len(Z)):
            wr.writerow([i, int(best[i])])

    dist = np.sqrt(d2[np.arange(len(Z)), best])
    qe = float(dist.mean())

    def neighbours(a, b):
        return abs(a // COLS - b // COLS) <= 1 and abs(a % COLS - b % COLS) <= 1

    te = float(np.mean([0.0 if neighbours(int(best[i]), int(second[i])) else 1.0
                        for i in range(len(Z))]))

    nodes_used = int(len(set(int(b) for b in best)))

    same = 0
    for k in range(NNODES):
        members = [species[i] for i in range(len(Z)) if int(best[i]) == k]
        if members:
            counts = {}
            for s in members:
                counts[s] = counts.get(s, 0) + 1
            same += max(counts.values())
    purity = float(same / len(Z))

    with open("results.json", "w") as f:
        json.dump({"qe": qe, "te": te, "nodes_used": nodes_used,
                   "purity": purity, "max_diff": max_diff}, f, indent=2)
    print(json.dumps({"qe": qe, "te": te, "nodes_used": nodes_used,
                      "purity": purity, "max_diff": max_diff}, indent=2))


if __name__ == "__main__":
    main()