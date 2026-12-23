# Many cuts at several scales vote

Keep the vote matrix S, but repeat the cut and the merge 25 times with a different seed of kmeans and a different number of small groups each time (16, 20, 24, 28, 32, 36, 40 in turn), every time down to 7 groups for the training rows and the new rows. Take as reference the run whose training groups agree best with all other runs (highest mean share of pairs of training rows that both runs treat alike, together in both or apart in both). Rename the groups of every run: a group gets the number of the reference group with which it shares most training rows. Every training row and every new row then gets the number that it received most often in the 25 runs.

Why: One cut with one number of small groups depends on chance: in some folds a small group that mixes cone shuffle run and bench jumping pulls the two tasks together. Such errors differ from run to run, while the borders between real tasks come back at every scale, so the majority keeps the right ones.

## run_python Smoke test: rqa seed 1, timing and group count of the 25 cuts

```python
"""Current best (two rounds of maps). The votes are the same; the cut and merge are repeated
25 times with different kmeans seeds and different numbers of small groups. The run that
agrees best with the others is the reference; the groups of every run are renamed to it,
and every row takes the label it received most often."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20
SIZES = (16, 20, 24, 28, 32, 36, 40)
RUNS = 25


def votes(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.ascontiguousarray(Ztr), np.ascontiguousarray(Zte)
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


def units(Z, lab, ridge=0.01):
    m = np.stack([Z[lab == g].mean(0) for g in range(lab.max() + 1)])
    P = (Z - m[lab]).T @ (Z - m[lab]) / (len(Z) - len(m))
    v, V = np.linalg.eigh(P + ridge * np.trace(P) / len(P) * np.eye(len(P)))
    H = V / np.sqrt(v)
    r, R = np.linalg.eigh(H.T @ np.cov(Z.T) @ H)
    return H @ R, np.sqrt(np.maximum(0, 1 - 1 / np.maximum(r, 1e-9)))


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = votes(Ztr, Zte, seed)
    a, _ = cut(S, T, seed)
    A, w = units(Ztr, merge(Ztr, a)[a])
    Ytr, Yte = Ztr @ A, Zte @ A
    for scale in (1.0, w):
        s, t = votes(Ytr * scale, Yte * scale, seed, maps=10)
        S, T = S + s, T + t

    # many cuts: different kmeans seeds and numbers of small groups
    runs_tr, runs_te = [], []
    for r in range(RUNS):
        a, b = cut(S, T, 1000 * seed + r, k=SIZES[r % len(SIZES)])
        final = merge(Ytr, a)
        runs_tr.append(final[a])
        runs_te.append(final[b])

    # reference: the run whose pairs of training rows agree most with those of the other runs
    iu, ju = np.triu_indices(len(Ztr), 1)
    alike = np.stack([g[iu] == g[ju] for g in runs_tr]).astype(float)   # runs x pairs
    agree = np.array([[np.mean(alike[p] == alike[q]) for q in range(RUNS)] for p in range(RUNS)])
    ref = int(np.argmax((agree.sum(1) - 1.0)))
    gref = runs_tr[ref]

    # rename every run to the reference group that shares most training rows
    votes_tr = np.zeros((len(Ztr), GROUPS))
    votes_te = np.zeros((len(Zte), GROUPS))
    for r in range(RUNS):
        C = np.zeros((GROUPS, GROUPS))
        np.add.at(C, (runs_tr[r], gref), 1)
        mapping = C.argmax(1)
        votes_tr[np.arange(len(Ztr)), mapping[runs_tr[r]]] += 1
        votes_te[np.arange(len(Zte)), mapping[runs_te[r]]] += 1
    return votes_tr.argmax(1), votes_te.argmax(1)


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
exit code: 0   time: 31.86 s
--- stdout ---
{'rqa': 0.9328703703703703, 'mean': 0.9328703703703703} time 30.1
groups [0, 1, 2, 3, 4, 5, 6] [0, 1, 2, 3, 4, 5, 6]

```

## score Repeat cut and merge 25 times at 16 to 40 small groups, majority vote after renaming to a reference run

```python
"""Current best (two rounds of maps). The votes are the same; the cut and merge are repeated
25 times with different kmeans seeds and different numbers of small groups. The run that
agrees best with the others is the reference; the groups of every run are renamed to it,
and every row takes the label it received most often."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20
SIZES = (16, 20, 24, 28, 32, 36, 40)
RUNS = 25


def votes(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.ascontiguousarray(Ztr), np.ascontiguousarray(Zte)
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


def units(Z, lab, ridge=0.01):
    m = np.stack([Z[lab == g].mean(0) for g in range(lab.max() + 1)])
    P = (Z - m[lab]).T @ (Z - m[lab]) / (len(Z) - len(m))
    v, V = np.linalg.eigh(P + ridge * np.trace(P) / len(P) * np.eye(len(P)))
    H = V / np.sqrt(v)
    r, R = np.linalg.eigh(H.T @ np.cov(Z.T) @ H)
    return H @ R, np.sqrt(np.maximum(0, 1 - 1 / np.maximum(r, 1e-9)))


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = votes(Ztr, Zte, seed)
    a, _ = cut(S, T, seed)
    A, w = units(Ztr, merge(Ztr, a)[a])
    Ytr, Yte = Ztr @ A, Zte @ A
    for scale in (1.0, w):
        s, t = votes(Ytr * scale, Yte * scale, seed, maps=10)
        S, T = S + s, T + t

    # many cuts: different kmeans seeds and numbers of small groups
    runs_tr, runs_te = [], []
    for r in range(RUNS):
        a, b = cut(S, T, 1000 * seed + r, k=SIZES[r % len(SIZES)])
        final = merge(Ytr, a)
        runs_tr.append(final[a])
        runs_te.append(final[b])

    # reference: the run whose pairs of training rows agree most with those of the other runs
    iu, ju = np.triu_indices(len(Ztr), 1)
    alike = np.stack([g[iu] == g[ju] for g in runs_tr]).astype(float)   # runs x pairs
    agree = np.array([[np.mean(alike[p] == alike[q]) for q in range(RUNS)] for p in range(RUNS)])
    ref = int(np.argmax((agree.sum(1) - 1.0)))
    gref = runs_tr[ref]

    # rename every run to the reference group that shares most training rows
    votes_tr = np.zeros((len(Ztr), GROUPS))
    votes_te = np.zeros((len(Zte), GROUPS))
    for r in range(RUNS):
        C = np.zeros((GROUPS, GROUPS))
        np.add.at(C, (runs_tr[r], gref), 1)
        mapping = C.argmax(1)
        votes_tr[np.arange(len(Ztr)), mapping[runs_tr[r]]] += 1
        votes_te[np.arange(len(Zte)), mapping[runs_te[r]]] += 1
    return votes_tr.argmax(1), votes_te.argmax(1)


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
mean 0.9525, best so far 0.9488 on the same seeds: +0.0038 (standard error 0.0015; children better / worse: 14 / 4)
  rqa       0.9288  (+0.0052)
  autocorr  0.9763  (+0.0023)
time 104.2 s. Score calls left: 2.
```

## Summary

```
Built many_cuts.py: keep the current best's votes (both rounds), then repeat cut and merge to 7 for 25 runs with kmeans seeds 1000*seed+r and small-group counts 16,20,24,28,32,36,40 in turn. Reference = run whose training pairs agree most with the other runs; every run is renamed to the reference group sharing most training rows; each row takes its most frequent label over the 25 runs. Score: mean 0.9525 vs best 0.9488 (+0.0038, SE 0.0015; children better/worse 14/4). rqa +0.005 (0.9288), autocorr +0.002 (0.9763). Below the 0.005 threshold, so inconclusive; the best-looking gain is on rqa. Most likely reason: majority voting over cuts removes run-specific merge errors (guess; not tested separately). Smoke test rqa seed 1: 30 s, 7 groups.
```

