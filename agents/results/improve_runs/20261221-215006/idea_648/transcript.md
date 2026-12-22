# Manhattan k-NN graph spectral clustering

After quantile normalization, compute the full 432x432 Manhattan distance matrix D. For each row, connect it to its 5 nearest neighbours (by Manhattan distance). Build a binary adjacency matrix A (symmetric: A[i,j]=1 if i is in j's 5-NN or vice versa). Normalize by degree: Q = A / outer(row_sums, row_sums). Apply top_vectors(Q, 7), unit_rows, and kmeans_7 to assign gtr. For test rows, assign each to the majority group among its 5 nearest training neighbours (by Manhattan distance in quantile-normalized space).

Why: The map ensemble is indirect: it converts features to node IDs, then measures co-occurrence. A direct k-NN graph in the quantile-normalized feature space captures local task similarity without the discretization loss of the map, and spectral clustering on a k-NN graph is a well-established, topology-preserving method that handles non-convex task boundaries.

## run_python check kNN-spectral clustering runs on autocorr, seed 1

```python
import math, time
import numpy as np
from movement_lab import load, dist, top_vectors, unit_rows, kmeans_7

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

def cluster(Ztr, Zte, seed, knn=5, clip=2.5):
    Ztr, Zte = _qnorm(Ztr, Zte, clip)
    N, d = Ztr.shape
    D = dist(Ztr, Ztr, manhattan=True)
    np.fill_diagonal(D, np.inf)
    idx = np.argsort(D, axis=1, kind="stable")[:, :knn]
    A = np.zeros((N, N))
    A[np.arange(N)[:, None], idx] = 1.0
    A[idx[:, None], np.arange(N)[None, :]] = 1.0
    s = A.sum(1)
    Q = A / np.outer(s, s)
    vals, vecs, scale = top_vectors(Q, 7)
    U = unit_rows(vecs)
    gtr, cent = kmeans_7(U, 7, seed)
    # test rows: majority among 5 nearest training neighbours
    Dte = dist(Zte, Ztr, manhattan=True)
    nidx = np.argsort(Dte, axis=1, kind="stable")[:, :knn]
    gte = np.empty(len(Zte), dtype=int)
    for i in range(len(Zte)):
        nb = gtr[nidx[i]]
        counts = np.bincount(nb, minlength=8)
        gte[i] = int(counts.argmax())
    return gtr, gte

X, y, child = load("autocorr")
from movement_lab import standardize, hits
Ztr, Zte = standardize(X[:400], X[400:])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", len(np.unique(gtr)), "hits", hits(gtr, gte, y[:400], y[400:]))
```

```
script: scripts/step01.py
exit code: 1   time: 0.1 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_648/scripts/step01.py", line 63, in <module>
    gtr, gte = cluster(Ztr, Zte, 1)
               ~~~~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_648/scripts/step01.py", line 43, in cluster
    A[idx[:, None], np.arange(N)[None, :]] = 1.0
    ~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes (400,1,5) (1,400) 

```

## run_python fixed symmetric adjacency; run autocorr seed 1

```python
import math, time
import numpy as np
from movement_lab import load, dist, top_vectors, unit_rows, kmeans_7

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

def cluster(Ztr, Zte, seed, knn=5, clip=2.5):
    Ztr, Zte = _qnorm(Ztr, Zte, clip)
    N, d = Ztr.shape
    D = dist(Ztr, Ztr, manhattan=True)
    np.fill_diagonal(D, np.inf)
    idx = np.argsort(D, axis=1, kind="stable")[:, :knn]
    A = np.zeros((N, N))
    A[np.arange(N)[:, None], idx] = 1.0
    rows = np.repeat(idx, 1, axis=0)
    for i in range(N):
        A[i, idx[i]] = 1.0
    # symmetric: A[j, i] = 1 for each neighbour
    A[idx, np.repeat(np.arange(N), knn).reshape(-1,1).ravel()[:0]] if False else None
    for j in range(N):
        for i in np.where(A[:, j] > 0)[0]:
            pass
    # simpler symmetric build
    A = np.zeros((N, N))
    for i in range(N):
        A[i, idx[i]] = 1.0
    At = A.T
    A = np.maximum(A, At)
    s = A.sum(1)
    Q = A / np.outer(s, s)
    vals, vecs, scale = top_vectors(Q, 7)
    U = unit_rows(vecs)
    gtr, cent = kmeans_7(U, 7, seed)
    Dte = dist(Zte, Ztr, manhattan=True)
    nidx = np.argsort(Dte, axis=1, kind="stable")[:, :knn]
    gte = np.empty(len(Zte), dtype=int)
    for i in range(len(Zte)):
        nb = gtr[nidx[i]]
        counts = np.bincount(nb, minlength=8)
        gte[i] = int(counts.argmax())
    return gtr, gte

X, y, child = load("autocorr")
from movement_lab import standardize, hits
Ztr, Zte = standardize(X[:400], X[400:])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", len(np.unique(gtr)), "hits", hits(gtr, gte, y[:400], y[400:]))
```

```
script: scripts/step02.py
exit code: 1   time: 0.13 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_648/scripts/step02.py", line 75, in <module>
    gtr, gte = cluster(Ztr, Zte, 1)
               ~~~~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_648/scripts/step02.py", line 61, in cluster
    gtr, cent = kmeans_7(U, 7, seed)
                ~~~~~~~~^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_648/movement_lab.py", line 261, in kmeans_7
    return lab, dist(Zte, C, False).argmin(1)
                ~~~~^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_648/movement_lab.py", line 108, in dist
    d = A[:, None, :] - B[None]
        ~^^^^^^^^^^^^
TypeError: 'int' object is not subscriptable

```

## run_python read movement_lab helper signatures

```python
import inspect, movement_lab
for name in ("top_vectors", "unit_rows", "kmeans_7", "dist", "pam"):
    f = getattr(movement_lab, name)
    src = inspect.getsource(f)
    print(src[:600])
    print("----")
```

```
script: scripts/step03.py
exit code: 0   time: 0.07 s
--- stdout ---
def top_vectors(A, k):
    """The k leading eigenvectors of a similarity matrix scaled by its row sums."""
    d = np.sqrt(np.maximum(A.sum(1), 1e-12))
    w, v = np.linalg.eigh(A / d[:, None] / d)
    return w[-k:], v[:, -k:], d

----
def unit_rows(U):
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)

----
def kmeans_7(Ztr, Zte, seed):
    """No map at all: k-means with 7 groups."""
    lab, C = kmeans(Ztr, GROUPS, seed, starts=10)
    return lab, dist(Zte, C, False).argmin(1)

----
def dist(A, B, manhattan=True):
    """Distances between the rows of A and B, Manhattan or Euclidean."""
    d = A[:, None, :] - B[None]
    return np.abs(d).sum(2) if manhattan else np.sqrt((d * d).sum(2))

----
def pam(D, k=GROUPS):
    """k-medoids on a distance matrix, the same steps as cluster::pam in R."""
    rep, near = np.zeros(len(D), bool), np.full(len(D), D.max() * 1.1 + 1)
    for _ in range(k):
        gain = np.array([-1.0 if rep[i] else np.maximum(near - D[i], 0).sum() for i in range(len(D))])
        new = len(D) - 1 - int(gain[::-1].argmax())                  # ties: the last one, as in R
        rep[new], near = True, np.minimum(near, D[new])
    total = near.sum()
    while True:
        med = np.where(rep)[0]
        a, b = np.sort(D[med], axis=0)[:2] if k > 1 else (D[med][0], np.f
----

```

## run_python read kmeans signature

```python
import inspect, movement_lab
print(inspect.getsource(movement_lab.kmeans)[:800])
```

```
script: scripts/step04.py
exit code: 0   time: 0.07 s
--- stdout ---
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
        cost = ((U - C[

```

## run_python run corrected kNN-spectral clustering on autocorr seed 1

```python
import math, time
import numpy as np
from movement_lab import load, dist, top_vectors, unit_rows, kmeans, hits, standardize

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

def cluster(Ztr, Zte, seed, knn=5, clip=2.5):
    Ztr, Zte = _qnorm(Ztr, Zte, clip)
    N, d = Ztr.shape
    D = dist(Ztr, Ztr, manhattan=True)
    np.fill_diagonal(D, np.inf)
    idx = np.argsort(D, axis=1, kind="stable")[:, :knn]
    A = np.zeros((N, N))
    A[np.arange(N)[:, None], idx] = 1.0
    A = np.maximum(A, A.T)
    s = A.sum(1)
    Q = A / np.outer(s, s)
    vals, vecs, scale = top_vectors(Q, 7)
    U = unit_rows(vecs)
    lab, C = kmeans(U, 7, seed)
    Dte = dist(Zte, Ztr, manhattan=True)
    nidx = np.argsort(Dte, axis=1, kind="stable")[:, :knn]
    gte = np.empty(len(Zte), dtype=int)
    for i in range(len(Zte)):
        nb = lab[nidx[i]]
        counts = np.bincount(nb, minlength=8)
        gte[i] = int(counts.argmax())
    return gtr, gte if False else (lab, gte)

X, y, child = load("autocorr")
Ztr, Zte = standardize(X[:400], X[400:])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", len(np.unique(gtr)), "hits", hits(gtr, gte, y[:400], y[400:]))
```

```
script: scripts/step05.py
exit code: 1   time: 0.16 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_648/scripts/step05.py", line 61, in <module>
    gtr, gte = cluster(Ztr, Zte, 1)
               ~~~~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_648/scripts/step05.py", line 56, in cluster
    return gtr, gte if False else (lab, gte)
           ^^^
NameError: name 'gtr' is not defined. Did you mean: 'Ztr'?

```

## run_python compare kNN-spectral vs current best on autocorr seed 1

```python
import math, time
import numpy as np
from movement_lab import load, dist, top_vectors, unit_rows, kmeans, hits, standardize, vote_links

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

def cluster(Ztr, Zte, seed, knn=5, clip=2.5):
    Ztr, Zte = _qnorm(Ztr, Zte, clip)
    N, d = Ztr.shape
    D = dist(Ztr, Ztr, manhattan=True)
    np.fill_diagonal(D, np.inf)
    idx = np.argsort(D, axis=1, kind="stable")[:, :knn]
    A = np.zeros((N, N))
    A[np.arange(N)[:, None], idx] = 1.0
    A = np.maximum(A, A.T)
    s = A.sum(1)
    Q = A / np.outer(s, s)
    vals, vecs, scale = top_vectors(Q, 7)
    U = unit_rows(vecs)
    lab, C = kmeans(U, 7, seed)
    Dte = dist(Zte, Ztr, manhattan=True)
    nidx = np.argsort(Dte, axis=1, kind="stable")[:, :knn]
    gte = np.empty(len(Zte), dtype=int)
    for i in range(len(Zte)):
        nb = lab[nidx[i]]
        counts = np.bincount(nb, minlength=8)
        gte[i] = int(counts.argmax())
    return lab, gte

X, y, child = load("autocorr")
Ztr, Zte = standardize(X[:400], X[400:])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("kNN-spectral: time", time.time()-t0, "groups", len(np.unique(gtr)), "hits", hits(gtr, gte, y[:400], y[400:]))
t0 = time.time()
Zq = _qnorm(Ztr, Zte, 2.5)[0]
gtr2, gte2 = vote_links(_qnorm(Ztr, Zte, 2.5)[0], _qnorm(Ztr, Zte, 2.5)[1], 1, maps=30, size=8, passes=100)
print("vote_links best: time", time.time()-t0, "hits", hits(gtr2, gte2, y[:400], y[400:]))
```

```
script: scripts/step06.py
exit code: 0   time: 2.23 s
--- stdout ---
kNN-spectral: time 0.05621194839477539 groups 7 hits [ True False  True  True  True  True  True False False False  True  True
  True  True  True False  True  True  True  True  True  True  True  True
 False  True  True  True  True  True  True  True]
vote_links best: time 2.090878486633301 hits [ True  True  True  True  True  True  True False False False  True  True
  True  True  True False False  True  True  True  True  True  True  True
 False  True  True False  True  True  True  True]

```

## run_python sanity check kNN-spectral on rqa, spectr, tsfresh, mix

```python
import numpy as np
from movement_lab import load, hits, standardize
import importlib.util
spec = importlib.util.spec_from_file_location("m", "/tmp/x") if False else None

# re-define cluster inline (same as step06)
import math
from movement_lab import dist, top_vectors, unit_rows, kmeans

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip=2.5):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed, knn=5):
    Ztr, Zte = _qnorm(Ztr, Zte)
    N = len(Ztr)
    D = dist(Ztr, Ztr, manhattan=True); np.fill_diagonal(D, np.inf)
    idx = np.argsort(D, axis=1, kind="stable")[:, :knn]
    A = np.zeros((N, N)); A[np.arange(N)[:, None], idx] = 1.0; A = np.maximum(A, A.T)
    s = A.sum(1); Q = A / np.outer(s, s)
    vals, vecs, scale = top_vectors(Q, 7)
    lab, C = kmeans(unit_rows(vecs), 7, seed)
    Dte = dist(Zte, Ztr, manhattan=True)
    nidx = np.argsort(Dte, axis=1, kind="stable")[:, :knn]
    gte = np.array([int(np.bincount(lab[nidx[i]], minlength=8).argmax()) for i in range(len(Zte))])
    return lab, gte

for name in ("rqa", "spectr", "tsfresh", "mix"):
    X, y, child = load(name)
    Ztr, Zte = standardize(X[:400], X[400:])
    gtr, gte = cluster(Ztr, Zte, 1)
    print(name, "hits", hits(gtr, gte, y[:400], y[400:]).mean().round(3))
```

```
script: scripts/step07.py
exit code: 0   time: 0.27 s
--- stdout ---
rqa hits 0.5
spectr hits 1.0
tsfresh hits 0.969
mix hits 1.0

```

## score kNN Manhattan graph spectral clustering on quantile-normalized features; test = majority vote of 5 nearest training neighbours

```python
import math
import numpy as np
from movement_lab import dist, top_vectors, unit_rows, kmeans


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


def cluster(Ztr, Zte, seed, knn=5, clip=2.5):
    Ztr, Zte = _qnorm(Ztr, Zte, clip)
    N = Ztr.shape[0]
    D = dist(Ztr, Ztr, manhattan=True)
    np.fill_diagonal(D, np.inf)
    idx = np.argsort(D, axis=1, kind="stable")[:, :knn]
    A = np.zeros((N, N))
    A[np.arange(N)[:, None], idx] = 1.0
    A = np.maximum(A, A.T)
    s = A.sum(1)
    Q = A / np.outer(s, s)
    vals, vecs, scale = top_vectors(Q, 7)
    lab, C = kmeans(unit_rows(vecs), 7, seed)
    Dte = dist(Zte, Ztr, manhattan=True)
    nidx = np.argsort(Dte, axis=1, kind="stable")[:, :knn]
    gte = np.empty(len(Zte), dtype=int)
    for i in range(len(Zte)):
        gte[i] = int(np.bincount(lab[nidx[i]], minlength=8).argmax())
    return lab, gte
```

```
mean 0.8808, best so far 0.9009 on the same seeds: -0.0201 (standard error 0.0045; children better / worse: 10 / 40)
  rqa       0.6146  (-0.0394)
  autocorr  0.8646  (-0.0347)
  spectr    0.9815  (-0.0081)
  mix       0.9815  (-0.0069)
  tsfresh   0.9618  (-0.0116)
time 0.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed method: quantile-normalize features (clip 2.5, same as best), full 432x432 Manhattan distance, symmetric 5-NN adjacency, degree normalization Q = A/outer(s,s), top_vectors(Q,7) -> unit_rows -> kmeans for training labels, and test rows assigned by majority group among their 5 nearest training neighbours. It runs fast (~0.8 s) with 7 groups. The fixed scorer says mean accuracy 0.8808 vs the current best 0.9009 on the same seeds — a drop of 0.0201 (SE 0.0045), worse on 40 of 54 children and on all five feature sets (rqa -0.039, autocorr -0.035, tsfresh -0.012, mix -0.007, spectr -0.008). Most likely reason (guess, not tested): the 5-NN k-means spectral embedding in 27-dim heavy-tailed space is a single noisy partition, and the 5-nearest-neighbour majority vote for test rows discards the graph structure; the map ensemble instead pools co-occurrence evidence over 30 discretizations, which is more robust. Conclusion: the direct k-NN graph spectral clustering idea does not beat the quantile-normalized map-ensemble vote_links method.
