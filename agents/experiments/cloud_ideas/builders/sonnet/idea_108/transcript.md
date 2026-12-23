# Many cuts at several scales vote

Keep the vote matrix S, but repeat the cut and the merge 25 times with a different seed of kmeans and a different number of small groups each time (16, 20, 24, 28, 32, 36, 40 in turn), every time down to 7 groups for the training rows and the new rows. Take as reference the run whose training groups agree best with all other runs (highest mean share of pairs of training rows that both runs treat alike, together in both or apart in both). Rename the groups of every run: a group gets the number of the reference group with which it shares most training rows. Every training row and every new row then gets the number that it received most often in the 25 runs.

Why: One cut with one number of small groups depends on chance: in some folds a small group that mixes cone shuffle run and bench jumping pulls the two tasks together. Such errors differ from run to run, while the borders between real tasks come back at every scale, so the majority keeps the right ones.

## run_python runtime, group sizes, rqa seed 1

```python
import sys, time
import numpy as np
sys.path.insert(0, "/home/claude/desks/sonnet_builds/idea_108")
import movement_lab as ml
import many as r

X, y, child = ml.load("rqa")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = ml.standardize(X[tr], X[te])
t = time.time()
g, h = r.cluster(A, B, 1)
print("one fold s", round(time.time() - t, 1), "groups", len(set(g)), np.bincount(g))
for k in range(7):
    print(k, np.bincount(y[tr][g == k], minlength=8)[1:])
t = time.time()
print(ml.score(r.cluster, sets=("rqa",), seeds=(1,)), "s", round(time.time() - t))

```

```
script: scripts/step01.py
exit code: 0   time: 45.35 s
--- stdout ---
one fold s 4.8 groups 7 [46 55 48 48 49 92 46]
0 [ 4  0  2  0  0  0 40]
1 [ 0  0  3 48  1  3  0]
2 [ 0  3  0  0  0 45  0]
3 [ 0  1  0  0 47  0  0]
4 [44  0  0  0  0  0  5]
5 [ 0 91  1  0  0  0  0]
6 [ 0  1 42  0  0  0  3]
{'rqa': 0.9328703703703703, 'mean': 0.9328703703703703} s 40

```

## score final cut and merge replaced by majority vote of 25 cuts with 16 to 40 small groups

```python
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20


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


def cut(S, T, seed, k=SMALL, vectors=VECTORS, spectrum=None):
    """k groups of the training rows by spectral clustering, new rows go to the nearest centre."""
    w, U, d = top_vectors(S, vectors) if spectrum is None else spectrum
    lab, centres = kmeans(unit_rows(U), k, seed, starts=10)
    used = np.unique(lab)                                             # no empty groups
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
    """(A, w): directions in units of the scatter inside the groups, and their weights."""
    m = np.stack([Z[lab == g].mean(0) for g in range(lab.max() + 1)])
    P = (Z - m[lab]).T @ (Z - m[lab]) / (len(Z) - len(m))
    v, V = np.linalg.eigh(P + ridge * np.trace(P) / len(P) * np.eye(len(P)))
    H = V / np.sqrt(v)
    r, R = np.linalg.eigh(H.T @ np.cov(Z.T) @ H)
    return H @ R, np.sqrt(np.maximum(0, 1 - 1 / np.maximum(r, 1e-9)))


def many_cuts(S, T, Y, seed, runs=25, sizes=(16, 20, 24, 28, 32, 36, 40)):
    """Cut and merge many times; the run that agrees best with the others gives the numbers
    of the groups, every row takes the number it gets most often."""
    spectrum = top_vectors(S, VECTORS)
    train, new = [], []
    for j in range(runs):
        a, b = cut(S, T, 100 * seed + j, k=sizes[j % len(sizes)], spectrum=spectrum)
        final = merge(Y, a)
        train.append(final[a])
        new.append(final[b])
    together = [g[:, None] == g[None] for g in train]
    agree = [sum((p == q).mean() for j, q in enumerate(together) if j != i) for i, p in enumerate(together)]
    ref = train[int(np.argmax(agree))]
    count_tr, count_te = np.zeros((len(train[0]), GROUPS)), np.zeros((len(new[0]), GROUPS))
    for g, h in zip(train, new):
        shared = np.zeros((GROUPS, GROUPS))
        np.add.at(shared, (g, ref), 1)
        name = shared.argmax(1)
        count_tr[np.arange(len(g)), name[g]] += 1
        count_te[np.arange(len(h)), name[h]] += 1
    return count_tr.argmax(1), count_te.argmax(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = votes(Ztr, Zte, seed)
    a, _ = cut(S, T, seed)
    A, w = units(Ztr, merge(Ztr, a)[a])
    Ytr, Yte = Ztr @ A, np.stack([z @ A for z in Zte])
    for scale in (1.0, w):
        s, t = votes(Ytr * scale, Yte * scale, seed, maps=10)
        S, T = S + s, T + t
    return many_cuts(S, T, Ytr, seed)

```

```
mean 0.9523, best so far 0.9488 on the same seeds: +0.0035 (standard error 0.0015; children better / worse: 14 / 5)
  rqa       0.9277  (+0.0041)
  autocorr  0.9769  (+0.0029)
time 304.3 s. Score calls left: 2.
```

## Summary

```
Built as described on the final vote matrix: 25 cuts (16 to 40 small groups, different kmeans seeds) each merged to 7, renamed to the run with the highest mean pair agreement, majority per row. Mean 0.9523 vs 0.9488 (+0.0035, SE 0.0015, children 14 better / 5 worse): rqa +0.004, autocorr +0.003. The gain is below 0.005, so it does not count as a real improvement, and it costs about 300 s per score instead of much less. Guess, untested: the pooled vote matrix already averages most of the chance in a single cut.
```

