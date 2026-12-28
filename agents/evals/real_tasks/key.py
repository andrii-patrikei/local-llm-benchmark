"""The right answers of the real test, worked out by Claude. key.cpp does the same in another way, and both agree (key.json).

  python evals/real_tasks/key.py            # about a minute, compares with key.json
"""
import csv
import io
import json
import os
import sys
from itertools import combinations

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data")


def movement_csv(path):
    """The 432 recordings of the 54 children for development, as a normal table. The 27 locked children are not in it."""
    with np.load(os.path.join(DATA, "movement_dev.npz")) as f:
        X, y, child, names = f["X_mix"], f["y"], f["child"], f["names_mix"]
    s = io.StringIO()
    w = csv.writer(s, lineterminator="\n")
    w.writerow(["child", "task", *map(str, names)])
    w.writerows([str(c), int(t), *map(repr, map(float, x))] for c, t, x in zip(child, y, X))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(s.getvalue())


def movement():
    with np.load(os.path.join(DATA, "movement_dev.npz")) as f:
        return f["X_mix"], f["y"].astype(int), np.unique(f["child"], return_inverse=True)[1]


def z(A, ref=None):
    ref = A if ref is None else ref
    sd = ref.std(0, ddof=1)
    flat = np.ptp(ref, axis=0) == 0
    return np.where(flat, 0, (A - ref.mean(0)) / np.where(flat, 1, sd))


def own(X, c):
    Z = np.empty_like(X)
    for i in np.unique(c):
        Z[c == i] = z(X[c == i])
    return Z


def means(Z, y):
    return np.stack([Z[y == t].mean(0) for t in range(1, 8)])


def nearest(Z, M):
    return ((Z[:, None] - M[None]) ** 2).sum(2).argmin(1) + 1


def own_scale():
    X, y, c = movement()
    Z, common, mine = own(X, c), np.empty(len(y), int), np.empty(len(y), int)
    for f in range(9):
        te = c % 9 == f
        common[te] = nearest(z(X[te], X[~te]), means(z(X[~te]), y[~te]))
        mine[te] = nearest(Z[te], means(Z[~te], y[~te]))
    a, b = (np.bincount(c, p == y) for p in (common, mine))
    pairs = {(i, j): int(((y == i) & (common == j) | (y == j) & (common == i)).sum()) for i, j in combinations(range(1, 8), 2)}
    top = min(pairs, key=lambda p: (-pairs[p], p))
    return {"right_common": int(a.sum()), "right_own": int(b.sum()), "children_better": int((b > a).sum()), "children_worse": int((b < a).sum()), "mixed_up": [*top, pairs[top]]}


GRID = np.array([(i // 5, i % 5) for i in range(25)])
D2 = ((GRID[:, None] - GRID[None]) ** 2).sum(2)


def dist(A, B):
    return np.sqrt(((A[:, None] - B[None]) ** 2).sum(2))


def batch_map(Z):
    W = Z[np.arange(25) * len(Z) // 25].copy()
    for t in range(50):
        h = np.exp(-D2[:, dist(Z, W).argmin(1)] / (2 * (2.5 - 2 * t / 49) ** 2))
        W = h @ Z / h.sum(1, keepdims=True)
    return W


def seven(W):
    G, D = [[i] for i in range(25)], dist(W, W)
    while len(G) > 7:
        a, b = min(combinations(range(len(G)), 2), key=lambda p: D[np.ix_(G[p[0]], G[p[1]])].mean())
        G[a] += G.pop(b)
    return np.array([next(k for k, g in enumerate(G) if i in g) for i in range(25)])


def children_map():
    X, y, c = movement()
    Z = own(X, c)
    D = dist(Z, batch_map(Z))
    first, second = np.argsort(D, axis=1, kind="stable")[:, :2].T
    out = {"quantization_error": float(D.min(1).mean()), "topographic_error": float((D2[first, second] > 2).mean()), "empty_nodes": 25 - len(set(first))}
    right = np.zeros(2, int)
    for f in range(9):
        te = c % 9 == f
        W = batch_map(Z[~te])
        a, b, group = dist(Z[~te], W).argmin(1), dist(Z[te], W).argmin(1), seven(W)
        for k, g in enumerate((np.arange(25), group)):
            votes = np.zeros((25, 8), int)
            np.add.at(votes, (g[a], y[~te]), 1)
            name = np.where(votes.sum(1) > 0, votes.argmax(1), -1)
            right[k] += (name[g[b]] == y[te]).sum()
    return {**out, "right_by_node": int(right[0]), "right_by_group": int(right[1])}


def short_test():
    X, y, c = movement()
    Z, common, right, asked = own(X, c), 0, np.zeros(9, int), np.zeros(9, int)
    for f in range(9):
        te = c % 9 == f
        common += int((nearest(z(X[te], X[~te]), means(z(X[~te]), y[~te])) == y[te]).sum())
        M = means(Z[~te], y[~te])
        for i in np.unique(c[te]):
            rows = np.flatnonzero(c == i)
            for k in range(2, 9):
                for s in combinations(rows, k):
                    s = list(s)
                    right[k] += (nearest(z(X[s]), M) == y[s]).sum()
                    asked[k] += k
    share = right[2:] / asked[2:]
    k = 8
    while k > 2 and share[k - 3] > common / 432:
        k -= 1
    return {"share_own": share.tolist(), "share_common": common / 432, "enough": k, "right_with_3": int(right[3])}


def honest_features():
    X, y, c = movement()
    Z = own(X, c)

    def count(Z, y, c, parts, use):
        return sum(int((nearest(Z[c % parts == p][:, use], means(Z[c % parts != p][:, use], y[c % parts != p])) == y[c % parts == p]).sum()) for p in range(parts))

    def choose(Z, y, c):
        c, use = np.unique(c, return_inverse=True)[1], []
        for _ in range(5):
            use.append(max((j for j in range(27) if j not in use), key=lambda j: (count(Z, y, c, 8, [*use, j]), -j)))
        return use
    every, honest, folds = choose(Z, y, c), 0, []
    for f in range(9):
        te = c % 9 == f
        use = choose(Z[~te], y[~te], c[~te])
        folds.append(use)
        honest += int((nearest(Z[te][:, use], means(Z[~te][:, use], y[~te])) == y[te]).sum())
    return {"right_honest": honest, "right_convenient": count(Z, y, c, 9, every), "features_all": every, "features_fold_0": folds[0], "always_chosen": len(set.intersection(*map(set, folds)))}


def iris_more_often():
    with open(os.path.join(DATA, "iris.csv"), encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    kind = np.unique([r[-1] for r in rows], return_inverse=True)[1]          # setosa comes first
    Z = z(np.array([r[-5:-1] for r in rows], float))
    grid = np.array([(i // 5, i % 5) for i in range(40)])
    d2 = ((grid[:, None] - grid[None]) ** 2).sum(2)
    lists = {"a": np.arange(150), "b": np.concatenate([np.arange(150)] + [np.flatnonzero(kind == 0)] * 3)}
    nodes, qe = {k: np.zeros((20, 3), int) for k in lists}, {k: [] for k in lists}
    for key, pool in lists.items():
        for seed in range(1, 21):
            x = seed

            def u():
                nonlocal x
                x = (1103515245 * x + 12345) % 2 ** 31
                return x / 2 ** 31
            low, high = Z.min(0), Z.max(0)
            W = np.array([[low[j] + u() * (high[j] - low[j]) for j in range(4)] for _ in range(40)])
            for t in range(10000):
                v = Z[pool[int(u() * len(pool))]]
                s = 3 - 2.5 * t / 9999
                W += ((0.5 - 0.49 * t / 9999) * np.exp(-d2[((W - v) ** 2).sum(1).argmin()] / (2 * s * s)))[:, None] * (v - W)
            D = dist(Z, W)
            qe[key].append(D.min(1).mean())
            votes = np.zeros((40, 3), int)
            np.add.at(votes, (D.argmin(1), kind), 1)
            for n in votes:
                if (n == n.max()).sum() == 1:
                    nodes[key][seed - 1, n.argmax()] += 1
    a, b = nodes["a"], nodes["b"]
    return {"setosa_nodes_a": int(a[:, 0].sum()), "setosa_nodes_b": int(b[:, 0].sum()), "others_nodes_a": int(a[:, 1:].sum()), "others_nodes_b": int(b[:, 1:].sum()),
            "quantization_error_a": float(np.mean(qe["a"])), "quantization_error_b": float(np.mean(qe["b"])), "maps_with_more": int((b[:, 0] > a[:, 0]).sum())}


def growing_map():
    X = np.loadtxt(os.path.join(DATA, "digits.csv"), delimiter=",", skiprows=1, usecols=range(64))

    def train(W, n, rounds, a, b):
        g = np.array([(i // n, i % n) for i in range(n * n)])
        d2 = ((g[:, None] - g[None]) ** 2).sum(2)
        for t in range(rounds):
            h = np.exp(-d2[:, ((X[:, None] - W[None]) ** 2).sum(2).argmin(1)] / (2 * (a + (b - a) * t / (rounds - 1)) ** 2))
            W = h @ X / h.sum(1, keepdims=True)
        return W, rounds * len(X) * n * n

    def start(n):
        return X[np.arange(n * n) * 600 // (n * n)].copy()
    maps = {"normal": train(start(16), 16, 40, 8, 0.5), "rival": train(start(16), 16, 13, 8, 0.5)}
    W, work = train(start(4), 4, 10, 2, 0.5)
    for n in (8, 16):
        W, more = train(W.reshape(n // 2, n // 2, 64).repeat(2, 0).repeat(2, 1).reshape(-1, 64), n, 10, 2, 0.5)
        work += more
    maps["growing"] = W, work
    out = {}
    for name in ("normal", "growing", "rival"):
        D = dist(X, maps[name][0])
        out |= {f"work_{name}": maps[name][1], f"error_{name}": float(D.min(1).mean()), f"empty_{name}": 256 - len(set(D.argmin(1)))}
    return out


TASKS = {f.__name__: f for f in (own_scale, children_map, short_test, honest_features, iris_more_often, growing_map)}

if __name__ == "__main__":
    got = {name: f() for name, f in TASKS.items()}
    if "--write" in sys.argv:
        with open(os.path.join(HERE, "key.json"), "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(got, indent=1) + "\n")
    print(json.dumps(got, indent=1))
