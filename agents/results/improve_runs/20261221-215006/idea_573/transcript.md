# Cosine similarity instead of Manhattan in maps

Replace the Manhattan distance used inside vote_links with cosine distance (1 - cosine similarity). Concretely: before training each map, compute the cosine distance matrix between all quantile-normalized training rows and the 64 prototype vectors, and use this as the distance for selecting the best and second-best node. This requires computing distances as 1 - (A·B)/(||A||·||B||) row-by-row for prototypes. Everything else stays identical: 30 maps, size 8, 100 passes, quantile normalization with clip 2.5.

Why: Cosine distance ignores magnitude and focuses on directional similarity in 27-D space, which may better capture movement pattern shape differences than Manhattan distance, particularly for tasks that differ in direction rather than scale.

## run_python inspect vote_links, train_map, dist

```python
import inspect, movement_lab
src = inspect.getsource(movement_lab.vote_links)
print(src)
print("---")
print(inspect.getsource(movement_lab.train_map)[:2000])
print("---")
print(inspect.getsource(movement_lab.dist)[:1500])
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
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

---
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

---
def dist(A, B, manhattan=True):
    """Distances between the rows of A and B, Manhattan or Euclidean."""
    d = A[:, None, :] - B[None]
    return np.abs(d).sum(2) if manhattan else np.sqrt((d * d).sum(2))


```

## run_python list files

```python
import movement_lab, os
print(os.getcwd())
print([f for f in os.listdir('.')][:30])
```

```
script: scripts/step02.py
exit code: 0   time: 0.07 s
--- stdout ---
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_573
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']

```

## run_python inspect links and helpers

```python
import inspect, movement_lab
print(inspect.getsource(movement_lab.links))
print("---")
print(inspect.getsource(movement_lab.top_vectors))
print("---")
print(inspect.getsource(movement_lab.unit_rows))
print("---")
print(inspect.getsource(movement_lab.kmeans)[:800])
print("---")
print(inspect.getsource(movement_lab.robust_links))
```

```
script: scripts/step03.py
exit code: 0   time: 0.07 s
--- stdout ---
def links(Z, W, manhattan=True):
    """How many samples have nodes i and j as their best and second-best node (either order).
    The 'connectivity matrix' of Tasdemir & Merenyi (2009): which nodes belong together
    according to the data, not according to the distance between prototypes."""
    two = np.argsort(dist(Z, W, manhattan), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T

---
def top_vectors(A, k):
    """The k leading eigenvectors of a similarity matrix scaled by its row sums."""
    d = np.sqrt(np.maximum(A.sum(1), 1e-12))
    w, v = np.linalg.eigh(A / d[:, None] / d)
    return w[-k:], v[:, -k:], d

---
def unit_rows(U):
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)

---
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
---
def robust_links(Ztr, Zte, seed, size=5, passes=1000):
    """The same robust map, read through the links between its nodes."""
    W = train_map(Ztr, seed, size, passes=passes)
    lab = read_links(Ztr, W, seed)
    return lab[dist(Ztr, W).argmin(1)], lab[dist(Zte, W).argmin(1)]


```

## run_python run cosine-vote variant on autocorr, seed 1

```python
import time, numpy as np
from movement_lab import train_map, top_vectors, kmeans, unit_rows, GROUPS, score

def _cosdist(A, B):
    An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return 1.0 - An @ Bn.T

def cosine_vote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        Dtr = _cosdist(Ztr, W)
        a = Dtr.argmin(1)
        two = np.argsort(Dtr, axis=1)[:, :2]
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), 1)
        C += C.T
        C += np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        b = _cosdist(Zte, W).argmin(1)
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
out = score(cosine_vote, sets=("autocorr",), seeds=(1,))
print("cosine autocorr seed1:", out, "time %.1fs" % (time.time()-t0))
```

```
script: scripts/step04.py
exit code: 0   time: 8.99 s
--- stdout ---
cosine autocorr seed1: {'autocorr': 0.8287037037037037, 'mean': 0.8287037037037037} time 8.9s

```

## run_python baseline best on autocorr seed 1

```python
import time, numpy as np
from movement_lab import score, GROUPS
import best  # current best implementation in folder

t0 = time.time()
out = score(best.cluster, sets=("autocorr",), seeds=(1,))
print("best autocorr seed1:", out, "time %.1fs" % (time.time()-t0))
```

```
script: scripts/step05.py
exit code: 0   time: 10.05 s
--- stdout ---
best autocorr seed1: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} time 10.0s

```

## run_python compare cosine vs best on rqa seed 1

```python
import time, numpy as np
from movement_lab import train_map, top_vectors, kmeans, unit_rows, GROUPS, score

def _cosdist(A, B):
    An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return 1.0 - An @ Bn.T

def cosine_vote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        Dtr = _cosdist(Ztr, W)
        a = Dtr.argmin(1)
        two = np.argsort(Dtr, axis=1)[:, :2]
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), 1); C += C.T
        C += np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        b = _cosdist(Zte, W).argmin(1)
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import best
t0 = time.time()
print("cos rqa:", score(cosine_vote, sets=("rqa",), seeds=(1,)))
print("best rqa:", score(best.cluster, sets=("rqa",), seeds=(1,)))
print("time %.1fs" % (time.time()-t0))
```

```
script: scripts/step06.py
exit code: 0   time: 16.89 s
--- stdout ---
cos rqa: {'rqa': 0.6643518518518519, 'mean': 0.6643518518518519}
best rqa: {'rqa': 0.6597222222222222, 'mean': 0.6597222222222222}
time 16.8s

```

## run_python compare on spectr and mix, seed 1

```python
import time, numpy as np
from movement_lab import train_map, top_vectors, kmeans, unit_rows, GROUPS, score

def _cosdist(A, B):
    An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return 1.0 - An @ Bn.T

def cosine_vote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        Dtr = _cosdist(Ztr, W)
        a = Dtr.argmin(1)
        two = np.argsort(Dtr, axis=1)[:, :2]
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), 1); C += C.T
        C += np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        b = _cosdist(Zte, W).argmin(1)
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import best
t0 = time.time()
for s in ("spectr", "mix"):
    c = score(cosine_vote, sets=(s,), seeds=(1,))[s]
    b = score(best.cluster, sets=(s,), seeds=(1,))[s]
    print(f"{s}: cosine {c:.4f}  best {b:.4f}")
print("time %.1fs" % (time.time()-t0))
```

```
script: scripts/step07.py
exit code: 0   time: 37.16 s
--- stdout ---
spectr: cosine 0.9653  best 0.9907
mix: cosine 0.8542  best 0.9884
time 37.1s

```

## score cosine distance for best/second-best node selection in the 30-map vote, quantile norm kept

```python
import math
import numpy as np
from movement_lab import train_map, top_vectors, kmeans, unit_rows, GROUPS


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


def _cosdist(A, B):
    An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return 1.0 - An @ Bn.T


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        Dtr = _cosdist(Ztr, W)
        a = Dtr.argmin(1)
        two = np.argsort(Dtr, axis=1)[:, :2]
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), 1)
        C += C.T
        C += np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        b = _cosdist(Zte, W).argmin(1)
        T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8769, best so far 0.9009 on the same seeds: -0.0241 (standard error 0.0062; children better / worse: 9 / 38)
  rqa       0.6574  (+0.0035)
  autocorr  0.8183  (-0.0810)
  spectr    0.9676  (-0.0220)
  mix       0.9699  (-0.0185)
  tsfresh   0.9711  (-0.0023)
time 27.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea: replaced the Manhattan distances used for best/second-best node selection inside the 30-map vote_links pipeline (size 8, 100 passes, quantile normalization clip 2.5 kept identical) with cosine distance (1 - cosine similarity), computing the 432x64 row-to-prototype cosine matrix per map and building the links matrix from it.

Scores (official, all five sets, same seeds as best): mean 0.8769 vs best 0.9009, i.e. -0.0241 (se 0.0062), worse on 38 children and better on 9. Per set: rqa +0.004 (noise), autocorr -0.081, spectr -0.022, mix -0.019, tsfresh -0.002. The idea is clearly worse; not rescued.

Most likely reason: cosine distance discards row magnitude, but after quantile normalization the magnitude of a row's quantile scores carries real information about how extreme a segment's features are (task intensity/scale), which Manhattan distance on the quantile-normalized values uses directly. Also, in 27-D the cosine similarity of centered-ish quantile vectors concentrates and mixes sign patterns of all 27 features, blurring the robust per-feature comparisons that the Manhattan/quantile pipeline relies on. (Whether the map's own internal Manhattan winner selection interacting with cosine readout also hurts was not tested - guess.)
