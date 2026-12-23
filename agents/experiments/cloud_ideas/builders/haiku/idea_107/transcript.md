# Second round of maps in fluctuation units

Run the current method as it is, but stop merging at 12 groups. Compute P, the pooled covariance of the 27 clipped features inside these 12 groups (plus 1% of its mean diagonal on the diagonal), and T, the covariance of all training rows, and find the directions v_j and ratios r_j with T v = r P v, scaled so that v'Pv = 1. Every training row and every new row z gets the new coordinates y_j = sqrt(max(0, 1 - 1/r_j)) * v_j'z, so each direction is measured in units of its own fluctuation and directions that only fluctuate disappear. Then train the 20 maps a second time, on y instead of z, and do votes, cut and merge to 7 on y exactly as now; the groups of this second round are the result for training rows and new rows.

Why: In rqa the inner variance of a task is up to 6 in its longest direction and far below 1 in most others, and cone shuffle run and bench jumping differ by small steps across that direction, which a Manhattan distance in the raw features drowns. In units of the fluctuation the clouds become round, so the same maps can separate and place them; where the tasks are already far apart (the other sets) the votes stay as clear as they are.

## run_python Smoke test: rqa seed 1, timing and group count of the second round

```python
"""Current best, first round stopped at 12 groups; then the directions of the fluctuation
inside those groups (generalised eigenproblem T v = r P v) are the coordinates of a second
round of maps, cut and merge to 7."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20
MID = 12


def votes(Ztr, Zte, seed, maps=20, size=7, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T


def cut(S, T, seed, k=SMALL, vectors=VECTORS):
    w, U, d = top_vectors(S, vectors)
    lab, centres = kmeans(unit_rows(U), k, seed, starts=10)
    used = np.unique(lab)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return np.searchsorted(used, lab), ((V[:, None] - centres[used][None]) ** 2).sum(2).argmin(1)


def merge(Z, lab, k=GROUPS, ridge=0.1):
    G = lab.max() + 1
    member = [[g] for g in range(G)]
    n = np.bincount(lab).astype(float)
    m = np.stack([Z[lab == g].mean(0) for g in range(G)])
    inside = (Z - m[lab]).T @ (Z - m[lab])
    while len(n) > k:
        P = inside / (len(Z) - len(n))
        P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
        a, b = np.triu_indices(len(n), 1)
        e, h = m[a] - m[b], n[a] * n[b] / (n[a] + n[b])
        i = (h * (e @ np.linalg.inv(P) * e).sum(1)).argmin()
        a, b, e, h = a[i], b[i], e[i], h[i]
        inside = inside + h * np.outer(e, e)
        m[a], n[a] = (n[a] * m[a] + n[b] * m[b]) / (n[a] + n[b]), n[a] + n[b]
        m, n = np.delete(m, b, 0), np.delete(n, b)
        member[a] += member.pop(b)
    final = np.zeros(G, int)
    for g, small in enumerate(member):
        final[small] = g
    return final


def directions(Z, g, ridge=0.01):
    """Coordinates y = sqrt(max(0, 1 - 1/r)) * v'z, with T v = r P v and v'Pv = 1.
    P: pooled scatter inside the groups g (plus ridge), T: covariance of all rows Z."""
    Zc = Z - Z.mean(0)
    T = Zc.T @ Zc / (len(Z) - 1)
    R = Z - np.stack([Z[g == k].mean(0) if (g == k).any() else Z.mean(0) for k in range(g.max() + 1)])[g]
    P = R.T @ R / max(len(Z) - (g.max() + 1), 1)
    P = P + ridge * np.mean(np.diag(P)) * np.eye(len(P))
    L = np.linalg.cholesky(P)
    Li = np.linalg.inv(L)
    r, u = np.linalg.eigh(Li @ T @ Li.T)
    V = Li.T @ u                                   # v = L^-T u gives v'Pv = u'u = 1
    s = np.sqrt(np.maximum(0.0, 1 - 1 / np.maximum(r, 1e-12)))
    return V * s                                   # map: z -> z @ (V * s)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    a, b = cut(*votes(Ztr, Zte, seed), seed)
    g12 = merge(Ztr, a, k=MID)[a]
    D = directions(Ztr, g12)
    Ytr, Yte = Ztr @ D, Zte @ D
    a2, b2 = cut(*votes(Ytr, Yte, seed), seed)
    final = merge(Ytr, a2)
    return final[a2], final[b2]


if __name__ == "__main__":
    import time
    from movement_lab import score
    t0 = time.time()
    print(score(cluster, sets=("rqa",), seeds=(1,)), "time", round(time.time() - t0, 1))
    Xtr = np.random.default_rng(0).normal(size=(200, 27))
    g1, g2 = cluster(Xtr, Xtr[:20], 1)
    print("groups", sorted(set(g1.tolist())), sorted(set(g2.tolist())))

```

```
script: scripts/step01.py
exit code: 0   time: 9.34 s
--- stdout ---
{'rqa': 0.9004629629629629, 'mean': 0.9004629629629629} time 8.8
groups [0, 1, 2, 3, 4, 5, 6] [0, 1, 2, 3, 4, 5, 6]

```

## score Stop at 12 groups, fluctuation directions, second round of maps and merge to 7

```python
"""Current best, first round stopped at 12 groups; then the directions of the fluctuation
inside those groups (generalised eigenproblem T v = r P v) are the coordinates of a second
round of maps, cut and merge to 7."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20
MID = 12


def votes(Ztr, Zte, seed, maps=20, size=7, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T


def cut(S, T, seed, k=SMALL, vectors=VECTORS):
    w, U, d = top_vectors(S, vectors)
    lab, centres = kmeans(unit_rows(U), k, seed, starts=10)
    used = np.unique(lab)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return np.searchsorted(used, lab), ((V[:, None] - centres[used][None]) ** 2).sum(2).argmin(1)


def merge(Z, lab, k=GROUPS, ridge=0.1):
    G = lab.max() + 1
    member = [[g] for g in range(G)]
    n = np.bincount(lab).astype(float)
    m = np.stack([Z[lab == g].mean(0) for g in range(G)])
    inside = (Z - m[lab]).T @ (Z - m[lab])
    while len(n) > k:
        P = inside / (len(Z) - len(n))
        P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
        a, b = np.triu_indices(len(n), 1)
        e, h = m[a] - m[b], n[a] * n[b] / (n[a] + n[b])
        i = (h * (e @ np.linalg.inv(P) * e).sum(1)).argmin()
        a, b, e, h = a[i], b[i], e[i], h[i]
        inside = inside + h * np.outer(e, e)
        m[a], n[a] = (n[a] * m[a] + n[b] * m[b]) / (n[a] + n[b]), n[a] + n[b]
        m, n = np.delete(m, b, 0), np.delete(n, b)
        member[a] += member.pop(b)
    final = np.zeros(G, int)
    for g, small in enumerate(member):
        final[small] = g
    return final


def directions(Z, g, ridge=0.01):
    """Coordinates y = sqrt(max(0, 1 - 1/r)) * v'z, with T v = r P v and v'Pv = 1.
    P: pooled scatter inside the groups g (plus ridge), T: covariance of all rows Z."""
    Zc = Z - Z.mean(0)
    T = Zc.T @ Zc / (len(Z) - 1)
    R = Z - np.stack([Z[g == k].mean(0) if (g == k).any() else Z.mean(0) for k in range(g.max() + 1)])[g]
    P = R.T @ R / max(len(Z) - (g.max() + 1), 1)
    P = P + ridge * np.mean(np.diag(P)) * np.eye(len(P))
    L = np.linalg.cholesky(P)
    Li = np.linalg.inv(L)
    r, u = np.linalg.eigh(Li @ T @ Li.T)
    V = Li.T @ u                                   # v = L^-T u gives v'Pv = u'u = 1
    s = np.sqrt(np.maximum(0.0, 1 - 1 / np.maximum(r, 1e-12)))
    return V * s                                   # map: z -> z @ (V * s)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    a, b = cut(*votes(Ztr, Zte, seed), seed)
    g12 = merge(Ztr, a, k=MID)[a]
    D = directions(Ztr, g12)
    Ytr, Yte = Ztr @ D, Zte @ D
    a2, b2 = cut(*votes(Ytr, Yte, seed), seed)
    final = merge(Ytr, a2)
    return final[a2], final[b2]


if __name__ == "__main__":
    import time
    from movement_lab import score
    t0 = time.time()
    print(score(cluster, sets=("rqa",), seeds=(1,)), "time", round(time.time() - t0, 1))
    Xtr = np.random.default_rng(0).normal(size=(200, 27))
    g1, g2 = cluster(Xtr, Xtr[:20], 1)
    print("groups", sorted(set(g1.tolist())), sorted(set(g2.tolist())))

```

```
mean 0.9337, best so far 0.9280 on the same seeds: +0.0058 (standard error 0.0053; children better / worse: 20 / 16)
  rqa       0.8999  (+0.0052)
  autocorr  0.9676  (+0.0064)
time 58.4 s. Score calls left: 2.
```

## Summary

```
Built second_round.py: the current best run to 12 groups, then the directions T v = r P v (P: pooled scatter inside the 12 groups plus 1% ridge, T: covariance of all training rows, v'Pv = 1), coordinates scaled by sqrt(max(0, 1-1/r)); the 20 maps, cut and merge to 7 are then run again on these coordinates. Score: mean 0.9337 vs best 0.9280 (+0.0058, SE 0.0053; children better/worse 20/16). rqa +0.005 (0.8999), autocorr +0.006 (0.9676). The gain is small and within about one standard error, so it may be noise. Most likely reason: the fluctuation-scaled coordinates make the clouds rounder for the maps (guess; not tested separately). Smoke test on rqa seed 1: 9 s, 7 groups.
```

