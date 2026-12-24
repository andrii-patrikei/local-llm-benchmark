import json
import math

import numpy as np

with open("iris.csv") as f:
    rows = [line.strip().replace('"', "").split(",") for line in f][1:]
X = np.array([[float(v) for v in r[:4]] for r in rows])
X = (X - X.mean(0)) / X.std(0)                              # std divides by n
species = np.array([r[4] for r in rows])
start, order = (np.loadtxt(name, dtype=int, skiprows=1) for name in ("start.csv", "order.csv"))
row, col = np.divmod(np.arange(40), 5)
T = 10000


def simple():
    W = [list(map(float, X[i])) for i in start]
    for t in range(T):
        x = [float(v) for v in X[order[t]]]
        best, least = 0, math.inf
        for k in range(40):
            d = sum((x[j] - W[k][j]) ** 2 for j in range(4))
            if d < least:
                best, least = k, d
        a, s = 0.5 * (0.01 / 0.5) ** (t / (T - 1)), 3 * (0.5 / 3) ** (t / (T - 1))
        for k in range(40):
            d2 = (k // 5 - best // 5) ** 2 + (k % 5 - best % 5) ** 2
            h = a * math.exp(-d2 / (2 * s * s))
            for j in range(4):
                W[k][j] += h * (x[j] - W[k][j])
    return np.array(W)


def fast():
    W, D2 = X[start].copy(), (row[:, None] - row) ** 2 + (col[:, None] - col) ** 2
    u = np.arange(T) / (T - 1)
    A, S = 0.5 * (0.01 / 0.5) ** u, 3 * (0.5 / 3) ** u
    for t in range(T):
        d = X[order[t]] - W
        b = (d * d).sum(1).argmin()
        W += (A[t] * np.exp(-D2[b] / (2 * S[t] ** 2)))[:, None] * d
    return W


W = fast()
max_diff = float(np.abs(W - simple()).max())
D = np.sqrt(((X[:, None] - W) ** 2).sum(2))
two = np.argsort(D, axis=1, kind="stable")[:, :2]
b, c = two.T
te = np.mean((abs(row[b] - row[c]) > 1) | (abs(col[b] - col[c]) > 1))
purity = sum(np.unique(species[b == k], return_counts=True)[1].max() for k in np.unique(b)) / len(X)
with open("weights.csv", "w") as f:
    f.write("node,row,col,w1,w2,w3,w4\n" + "".join(f"{k},{row[k]},{col[k]}," + ",".join(f"{v:.15g}" for v in W[k]) + "\n" for k in range(40)))
with open("nodes.csv", "w") as f:
    f.write("flower,node\n" + "".join(f"{i},{k}\n" for i, k in enumerate(b)))
out = {"qe": float(D.min(1).mean()), "te": float(te), "nodes_used": len(set(b.tolist())), "purity": float(purity), "max_diff": max_diff}
with open("results.json", "w") as f:
    json.dump(out, f)
print(out)
