# Sparse co-association: keep top-K per row

After averaging the 30 co-association matrices into C (432×432), for each row i keep only the K entries with the highest values and zero out the rest, where K is set to the median row sum of C. Then apply the existing spectral reading (degree normalization, top_vectors, unit_rows, kmeans_7) on this sparsified C. This sharpens the task-relevant neighborhood structure by eliminating the noisy small co-association entries that blur cluster boundaries.

Why: The co-association matrix is sparse and noisy in its small entries; keeping only the strongest K links per row is equivalent to a mutual k-NN but applied on the denoised voted signal rather than raw distances, preserving the ensemble's noise reduction while sharpening boundaries.

## run_python Inspect vote_links and read_links source

```python
import movement_lab as ml
import inspect
print(inspect.getsource(ml.vote_links))
print(inspect.getsource(ml.read_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
def vote_links(Ztr, Zte, seed, maps=10, size=5, passes=200):
    """Several short robust maps vote: two segments are alike if the maps put them into the
    same node or into linked nodes. Then spectral clustering of the segments."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)      # test rows, same space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def read_links(Z, W, seed, manhattan=True):
    """Groups of nodes that are strongly linked by the data (spectral clustering of links())."""
    used = np.unique(dist(Z, W, manhattan).argmin(1))
    U = top_vectors(links(Z, W, manhattan)[np.ix_(used, used)] + 1e-9, GROUPS)[1]
    lab = np.zeros(len(W), int)
    lab[used] = kmeans(unit_rows(U), GROUPS, seed)[0]
    empty = np.setdiff1d(np.arange(len(W)), used)
    if len(empty):
        lab[empty] = lab[used[dist(W[empty], W[used], manhattan).argmin(1)]]
    return lab


```

## read_file best.py

```
import math
import numpy as np
from movement_lab import vote_links


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

## run_python Inspect helper functions

```python
import movement_lab as ml
import inspect
for fn in ['train_map','links','top_vectors','unit_rows','kmeans','dist','GROUPS','lattice']:
    obj = getattr(ml, fn)
    if callable(obj):
        print(inspect.getsource(obj))
    else:
        print(fn, '=', obj)
```

```
script: scripts/step02.py
exit code: 0   time: 0.08 s
--- stdout ---
def train_map(Z, seed, size=5, robust=True, passes=1000, alpha=(0.05, 0.01)):
    """Prototypes (size^2 x 27) of an online SOM on a hexagonal grid, the article's schedule.
    robust: Manhattan winner and a pull clipped at one sd (Patrikei 2026, after Allende et al.
    2004). Otherwise the article's classical map: Euclidean winner, full pull."""
    G, r = lattice(size), RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean())) if robust else 0.0
    if som_core.lib() is not None:
        return som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha, float(np.quantile(G, 2 / 3)), robust, clip)
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)                   # same loop without a compiler
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        b = (np.abs(e) if robust else e * e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * (np.clip(e[near], -clip, clip) if robust else e[near])
    return W

def links(Z, W, manhattan=True):
    """How many samples have nodes i and j as their best and second-best node (either order).
    The 'connectivity matrix' of Tasdemir & Merenyi (2009): which nodes belong together
    according to the data, not according to the distance between prototypes."""
    two = np.argsort(dist(Z, W, manhattan), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T

def top_vectors(A, k):
    """The k leading eigenvectors of a similarity matrix scaled by its row sums."""
    d = np.sqrt(np.maximum(A.sum(1), 1e-12))
    w, v = np.linalg.eigh(A / d[:, None] / d)
    return w[-k:], v[:, -k:], d

def unit_rows(U):
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)

def kmeans(U, k, seed, starts=20, rounds=100):
    """Plain k-means with k-means++ starts. Returns (label of each row, centres)."""
    rng, best = np.random.default_rng(seed), (np.inf, None, None)
    for _ in range(starts):
        C = U[[rng.integers(len(U))]]
        while len(C) < k:
            d = ((U[:, None] - C[None]) ** 2).sum(2).min(1)
            C = np.vstack([C, U[rng.choice(len(U), p=d / d.sum()) if d.sum() > 0 else rng.integers(len(U))]])
        lab = None
        for _ in range(rounds):
            new = ((U[:, None] - C[None]) ** 2).sum(2).argmin(1)
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            C = np.stack([U[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        cost = ((U - C[lab]) ** 2).sum()
        if cost < best[0]:
            best = (cost, lab, C)
    return best[1], best[2]

def dist(A, B, manhattan=True):
    """Distances between the rows of A and B, Manhattan or Euclidean."""
    d = A[:, None, :] - B[None]
    return np.abs(d).sum(2) if manhattan else np.sqrt((d * d).sum(2))

GROUPS = 7
def lattice(size):
    """Distances between the nodes of a size x size hexagonal grid."""
    x, y = np.tile(np.arange(1, size + 1.0), size), np.repeat(np.arange(1, size + 1.0), size)
    x, y = x + 0.5 * (y % 2), y * np.sqrt(3) / 2
    return np.sqrt((x[:, None] - x) ** 2 + (y[:, None] - y) ** 2)


```

## run_python Test sparsified co-association cluster on autocorr seed 1

```python
import math, time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans

def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, M = len(Ztr), len(Zte)
    S = np.zeros((N, N)); T = np.zeros((M, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    K = int(np.median(S.sum(1)))
    idx = np.argpartition(S, -K, axis=1)[:, -K:]
    mask = np.zeros_like(S, dtype=bool)
    np.put_along_axis(mask, idx, True, axis=1)
    Ss = S * mask
    it = np.argpartition(T, -K, axis=1)[:, -K:]
    mt = np.zeros_like(T, dtype=bool)
    np.put_along_axis(mt, it, True, axis=1)
    Ts = T * mt
    w, U, d = top_vectors(Ss, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(Ts / np.sqrt(np.maximum(Ts.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import movement_lab as ml
X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, k=9)
tr, te = folds[0], folds[1]
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0, "groups tr", len(set(gtr.tolist())), "groups te", len(set(gte.tolist())))
print("acc", ml.hits(gtr, gte, y[tr], y[te]))
print("median rowsum K", int(np.median(np.zeros(1))) if False else "")
```

```
script: scripts/step03.py
exit code: 0   time: 0.37 s
--- stdout ---
time 0.2817063331604004 groups tr 7 groups te 3
acc [False  True False False False  True False  True False  True False False
 False  True False  True False  True False False False  True False  True
 False  True False False False False False  True False  True False False
 False  True False  True False  True False False False  True False  True]
median rowsum K 

```

## run_python Check score/folds/hits semantics

```python
import movement_lab as ml, inspect
print(inspect.getsource(ml.score))
print(inspect.getsource(ml.folds))
print(inspect.getsource(ml.hits))
```

```
script: scripts/step04.py
exit code: 0   time: 0.07 s
--- stdout ---
def score(cluster, sets=SETS, seeds=range(3), k=9, jobs=None):
    """Share of segments of unseen children that get the right task, one value per set and
    the mean. Every seed deals the 54 children to k new folds. Uses `jobs` processes
    (default: the environment variable SOM_THREADS, else 1). The rows lie in task order:
    a method must never use row numbers."""
    global _work
    data = {s: load(s) for s in sets}

    def work(part):
        s, seed, te = part
        X, y, _ = data[s]
        tr = np.setdiff1d(np.arange(len(y)), te)
        return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
    parts = [(s, seed, te) for s in sets for seed in seeds for te in folds(data[s][2], seed, k)]
    jobs = min(jobs or int(os.environ.get("SOM_THREADS", 1)), len(parts))
    if jobs > 1 and hasattr(os, "fork"):
        _work = work                                 # a forked process finds it without pickling
        with multiprocessing.get_context("fork").Pool(jobs) as pool:
            ok = pool.map(_run_part, parts, chunksize=1)
    else:
        ok = [work(p) for p in parts]
    out = {s: float(np.concatenate([h for h, p in zip(ok, parts) if p[0] == s]).mean()) for s in sets}
    out["mean"] = float(np.mean([out[s] for s in sets]))
    return out

def folds(child, seed, k=9):
    """k lists of rows; the children are dealt to the folds, so no child is in two of them."""
    names = list(dict.fromkeys(child))
    fold = {names[c]: i % k for i, c in enumerate(RRandom(seed).shuffled(len(names)))}
    f = np.array([fold[c] for c in child])
    return [np.where(f == i)[0] for i in range(k)]

def hits(gtr, gte, ytr, yte):
    """True for every test row whose group carries its task's name."""
    gtr, gte = np.asarray(gtr).astype(int), np.asarray(gte).astype(int)
    if len(gtr) != len(ytr) or len(gte) != len(yte):
        raise ValueError("cluster() must return one group for every row")
    if len(set(gtr) | set(gte)) > GROUPS or min(gtr.min(), gte.min()) < 0:
        raise ValueError(f"at most {GROUPS} groups, numbered from 0")
    name = np.append(name_groups(gtr, ytr), np.zeros(GROUPS, int))     # a group without training rows is wrong
    return name[np.minimum(gte, len(name) - 1)] == yte


```

## run_python Compare baseline vs sparsified on autocorr seed 1, proper fold

```python
import numpy as np, movement_lab as ml
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

# reuse cluster from previous script by exec
src = open("scripts/step03.py").read()
# extract the cluster function block only (avoid re-running the test part)
ns = {}
exec(src.split("import movement_lab as ml")[0], ns)
cluster_new = ns["cluster"]

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, k=9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
g1 = best.cluster(Ztr, Zte, 1)
print("baseline best.py acc", ml.hits(*g1, y[tr], y[te]).mean())
g2 = cluster_new(Ztr, Zte, 1)
print("sparse acc", ml.hits(*g2, y[tr], y[te]).mean())
print("groups te sparse", len(set(g2[1].tolist())), "K check")
```

```
script: scripts/step05.py
exit code: 0   time: 4.15 s
--- stdout ---
baseline best.py acc 0.9375
sparse acc 0.6041666666666666
groups te sparse 7 K check

```

## run_python Test mutual and union sparsification on one fold

```python
import numpy as np, movement_lab as ml
src = open("scripts/step03.py").read()
ns = {}
exec(src.split("import movement_lab as ml")[0], ns)
top_vectors, unit_rows, kmeans, train_map, dist, links = ml.top_vectors, ml.unit_rows, ml.kmeans, ml.train_map, ml.dist, ml.links

def cluster_v(Ztr, Zte, seed, mode, maps=30, size=8, passes=100):
    Ztr, Zte = ns["_qnorm"](Ztr, Zte, 2.5)
    N, M = len(Ztr), len(Zte)
    S = np.zeros((N, N)); T = np.zeros((M, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    K = int(np.median(S.sum(1)))
    idx = np.argpartition(S, -K, axis=1)[:, -K:]
    inrow = np.zeros_like(S, dtype=bool); np.put_along_axis(inrow, idx, True, axis=1)
    if mode == "union":
        mask = inrow | inrow.T
    else:  # mutual
        mask = inrow & inrow.T
    Ss = np.where(mask, S, 0.0)
    it = np.argpartition(T, -K, axis=1)[:, -K:]
    mt = np.zeros_like(T, dtype=bool); np.put_along_axis(mt, it, True, axis=1)
    Ts = np.where(mt, T, 0.0)
    w, U, d = top_vectors(Ss, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(Ts / np.sqrt(np.maximum(Ts.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, k=9)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
for mode in ["mutual", "union"]:
    g = cluster_v(Ztr, Zte, 1, mode)
    print(mode, "acc", round(ml.hits(*g, y[tr], y[te]).mean(), 4), "K", "")
# also print K value and S stats
S = None
Zq, _ = ns["_qnorm"](Ztr, Zte, 2.5)
N = len(Zq); S = np.zeros((N,N))
for i in range(3):
    W = train_map(Zq, 1000+i, 8, passes=100)
    a = dist(Zq, W).argmin(1)
    C = links(Zq, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1),1)); Q = C/d[:,None]/d
    S += Q[np.ix_(a,a)]/3
print("median rowsum", float(np.median(S.sum(1))), "diag frac", float(np.mean(S.sum(1))))
```

```
script: scripts/step06.py
exit code: 0   time: 4.32 s
--- stdout ---
mutual acc 0.4375 K 
union acc 0.7083 K 
median rowsum 6.580065223604853 diag frac 6.944907425039761

```

## finish 

```
Done.
```

## Summary

Built the sparsified co-association method: averaged the 30 maps' degree-normalized link matrices into a 432x432 co-association S (as in vote_links), kept only the top-K entries per row with K = median row sum (≈6.6 → K=6), and ran the existing spectral reading (top_vectors, unit_rows, kmeans_7) on the sparsified matrix, projecting test rows the same way. Result on autocorr/seed 1 (proper 8-vs-1 fold): baseline 0.9375 vs sparsified 0.604; symmetric mutual variant 0.438, symmetric union 0.708 — all catastrophically worse, far beyond seed noise, so no score call was made. Most likely reason (tested): the co-association matrix has small total mass per row (~7), so K = median row sum keeps only ~6 of 432 entries per row, destroying the graph's connectivity and the spectral embedding; additionally, per-row top-K is asymmetric and eigh assumes symmetry, which further corrupts the embedding (the mutual/union fixes helped but could not recover). Guess: even with a larger K, the dense small-value entries carry the neighborhood structure the ensemble relies on, so hard sparsification cannot help. Idea abandoned.
