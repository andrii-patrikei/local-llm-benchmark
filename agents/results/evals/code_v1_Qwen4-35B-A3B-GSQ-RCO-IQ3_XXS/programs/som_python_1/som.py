"""Self-organizing map (Kohonen) on the iris data.

Runs the training twice: once with plain Python loops, once vectorized
with NumPy, compares the final weights, computes quality measures and
writes weights.csv, nodes.csv and results.json.
"""
import csv
import json
import math

import numpy as np

ROWS, COLS = 8, 5
N_NODES = ROWS * COLS
STEPS = 10000


def read_iris():
    feats = []
    species = []
    with open("iris.csv") as f:
        r = csv.reader(f)
        next(r)  # header
        for row in r:
            if not row:
                continue
            feats.append([float(v) for v in row[:4]])
            species.append(row[4])
    return np.array(feats), species


def read_indices(path):
    out = []
    with open(path) as f:
        r = csv.reader(f)
        next(r)  # header
        for row in r:
            if row and row[0].strip() != "":
                out.append(int(row[0]))
    return out


def train_plain(X, start, order):
    """Training with plain Python loops; weights are lists of lists."""
    W = [[float(X[start[k], i]) for i in range(4)] for k in range(N_NODES)]
    node_row = [k // COLS for k in range(N_NODES)]
    node_col = [k % COLS for k in range(N_NODES)]
    n = len(order)
    for t in range(n):
        x = [float(X[order[t], i]) for i in range(4)]
        # best matching unit: smallest squared distance, lower number on ties
        best = 0
        best_d = math.inf
        for k in range(N_NODES):
            d = 0.0
            for i in range(4):
                diff = x[i] - W[k][i]
                d += diff * diff
            if d < best_d:
                best_d = d
                best = k
        alpha = 0.5 * (0.01 / 0.5) ** (t / (STEPS - 1))
        sigma = 3.0 * (0.5 / 3.0) ** (t / (STEPS - 1))
        denom = 2.0 * sigma * sigma
        br, bc = node_row[best], node_col[best]
        for k in range(N_NODES):
            dr = node_row[k] - br
            dc = node_col[k] - bc
            h = math.exp(-(dr * dr + dc * dc) / denom)
            c = alpha * h
            for i in range(4):
                W[k][i] += c * (x[i] - W[k][i])
    return np.array(W, dtype=np.float64)


def train_fast(X, start, order):
    """Vectorized NumPy version of the same training."""
    W = X[np.asarray(start)].astype(np.float64).copy()
    node_row = np.arange(N_NODES) // COLS
    node_col = np.arange(N_NODES) % COLS
    n = len(order)
    for t in range(n):
        x = X[order[t]].astype(np.float64)
        diff = x - W                       # (40, 4)
        d = np.sum(diff * diff, axis=1)    # sequential over 4 terms, like plain
        best = int(np.argmin(d))
        alpha = 0.5 * (0.01 / 0.5) ** (t / (STEPS - 1))
        sigma = 3.0 * (0.5 / 3.0) ** (t / (STEPS - 1))
        denom = 2.0 * sigma * sigma
        d2 = (node_row - node_row[best]) ** 2 + (node_col - node_col[best]) ** 2
        h = np.exp(-d2 / denom)
        W = W + (alpha * h)[:, None] * (x - W)
    return W


def main():
    raw, species = read_iris()
    start = read_indices("start.csv")
    order = read_indices("order.csv")
    assert len(start) == N_NODES and len(order) == STEPS

    # 1. z-score with population standard deviation (divide by n, not n-1)
    mean = raw.mean(axis=0)
    std = raw.std(axis=0, ddof=0)
    X = (raw - mean) / std

    Wp = train_plain(X, start, order)
    Wf = train_fast(X, start, order)
    max_diff = float(np.max(np.abs(Wf - Wp)))

    # quality measures on the final (fast) weights
    node_row = np.arange(N_NODES) // COLS
    node_col = np.arange(N_NODES) % COLS

    best = np.empty(len(X), dtype=int)
    second = np.empty(len(X), dtype=int)
    for i in range(len(X)):
        diff = X[i] - Wf
        d = np.sum(diff * diff, axis=1)
        order_idx = np.lexsort((np.arange(N_NODES), d))  # by distance, ties by node number
        best[i] = order_idx[0]
        second[i] = order_idx[1]

    dist_to_best = np.sqrt(np.sum((X - Wf[best]) ** 2, axis=1))
    qe = float(np.mean(dist_to_best))

    dr = np.abs(node_row[best] - node_row[second])
    dc = np.abs(node_col[best] - node_col[second])
    neighbour = (dr <= 1) & (dc <= 1)
    te = float(np.mean(~neighbour))

    nodes_used = int(len(np.unique(best)))

    total_pure = 0
    for k in range(N_NODES):
        members = [species[i] for i in range(len(X)) if best[i] == k]
        if members:
            counts = {}
            for s in members:
                counts[s] = counts.get(s, 0) + 1
            total_pure += max(counts.values())
    purity = total_pure / len(X)

    with open("weights.csv", "w") as f:
        f.write("node,row,col,w1,w2,w3,w4\n")
        for k in range(N_NODES):
            vals = ",".join("%.15g" % Wf[k][i] for i in range(4))
            f.write("%d,%d,%d,%s\n" % (k, node_row[k], node_col[k], vals))

    with open("nodes.csv", "w") as f:
        f.write("flower,node\n")
        for i in range(len(X)):
            f.write("%d,%d\n" % (i, best[i]))

    results = {
        "qe": qe,
        "te": te,
        "nodes_used": nodes_used,
        "purity": purity,
        "max_diff": max_diff,
    }
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("max_diff = %.3e" % max_diff)
    print("qe = %.6f  te = %.6f  nodes_used = %d  purity = %.6f"
          % (qe, te, nodes_used, purity))


if __name__ == "__main__":
    main()