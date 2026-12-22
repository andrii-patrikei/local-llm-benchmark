# Reliability-weighted feature distances

Before clipping, split Ztr columns into two halves using alternating rows and compute, for each feature, the absolute correlation between the two halves' sorted values is not suitable; instead use split-half reproducibility by correlating each feature with its own leave-one-out child profile is unavailable. Therefore use a simpler label-free rule: compute each column's median absolute deviation and clip at ±3, then weight columns by w_j=min(1, MAD_j/median(MAD)). Multiply Ztr and Zte columns by w_j before vote_links.

Why: Features with almost no robust variation can dominate winners after standardization when a few heavy-tailed values create the standard deviation. Suppressing only those nearly constant features preserves informative columns, unlike the failed redundancy downweighting.

## run_python Inspect working folder and vote_links signature

```python
import os
print(os.listdir('.'))
import movement_lab as ml
import inspect
print(inspect.signature(ml.vote_links))
print(inspect.getsource(ml.vote_links)[:1500])
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']
(Ztr, Zte, seed, maps=10, size=5, passes=200)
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


```

## run_python Check dist/train_map/links internals

```python
import movement_lab as ml
import inspect
print(inspect.getsource(ml.dist))
print(inspect.getsource(ml.train_map)[:2000])
print(inspect.getsource(ml.links))
```

```
script: scripts/step02.py
exit code: 0   time: 0.08 s
--- stdout ---
def dist(A, B, manhattan=True):
    """Distances between the rows of A and B, Manhattan or Euclidean."""
    d = A[:, None, :] - B[None]
    return np.abs(d).sum(2) if manhattan else np.sqrt((d * d).sum(2))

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


```

## run_python Run MAD-weighted variant on autocorr, seed 1, check timing/groups

```python
import numpy as np, time
from movement_lab import vote_links, load, SETS

def make_cluster(weight=True):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        if weight:
            med = np.median(Ztr, axis=0)
            mad = np.median(np.abs(Ztr - med), axis=0)
            m = np.median(mad)
            w = np.minimum(1.0, mad / m) if m > 0 else np.ones(Ztr.shape[1])
            Ztr, Zte = Ztr * w, Zte * w
        return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return cluster

t0=time.time()
c = make_cluster(True)
# quick run on one set, seed 1
import movement_lab as ml
X, y, child = ml.load('autocorr')
Z, Zt = ml.standardize(X[:216], X[216:])
gtr, gte = c(Z, Zt, 1)
print('run time', time.time()-t0, 'groups:', sorted(set(gtr.tolist())))
print('MAD stats: frac w==1:', np.mean(np.minimum(1.0, np.median(np.abs(Z-np.median(Z,0)),0)/np.median(np.median(np.abs(Z-np.median(Z,0)),0)))==1))
```

```
script: scripts/step03.py
exit code: 0   time: 1.27 s
--- stdout ---
run time 1.1797995567321777 groups: [0, 1, 2, 3, 4, 5, 6]
MAD stats: frac w==1: 0.5185185185185185

```

## run_python Local comparison best vs MAD-weighted on autocorr+spectr, seeds 1-2

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import vote_links

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def weighted(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    mad = np.median(np.abs(Ztr - np.median(Ztr, axis=0)), axis=0)
    m = np.median(mad)
    w = np.minimum(1.0, mad / m) if m > 0 else np.ones(Ztr.shape[1])
    return vote_links(Ztr * w, Zte * w, seed, maps=30, size=8, passes=100)

t0=time.time()
rb = ml.score(best, sets=("autocorr","spectr"), seeds=(1,2))
rw = ml.score(weighted, sets=("autocorr","spectr"), seeds=(1,2))
print('time', time.time()-t0)
print('best    :', rb)
print('weighted:', rw)
```

```
script: scripts/step04.py
exit code: 0   time: 68.65 s
--- stdout ---
time 68.56789445877075
best    : {'autocorr': 0.9016203703703703, 'spectr': 0.9814814814814815, 'mean': 0.9415509259259259}
weighted: {'autocorr': 0.9027777777777778, 'spectr': 0.9803240740740741, 'mean': 0.9415509259259259}

```

## score Current best (clip + 30 robust maps vote) plus per-column MAD weights w_j=min(1,MAD_j/median(MAD)) applied to Ztr and Zte before vote_links

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    # Reliability-weighted feature distances: suppress columns whose robust
    # spread is small relative to the typical column (heavy-tailed columns
    # keep a full standard deviation from a few extreme values but little
    # reproducible variation), so they cannot dominate Manhattan winners.
    mad = np.median(np.abs(Ztr - np.median(Ztr, axis=0)), axis=0)
    m = np.median(mad)
    w = np.minimum(1.0, mad / m) if m > 0 else np.ones(Ztr.shape[1])
    return vote_links(Ztr * w, Zte * w, seed, maps=30, size=8, passes=100)
```

```
mean 0.8898, best so far 0.8944 on the same seeds: -0.0046 (standard error 0.0030; children better / worse: 17 / 27)
  rqa       0.6354  (-0.0023)
  autocorr  0.9074  (+0.0012)
  spectr    0.9792  (-0.0023)
  mix       0.9769  (-0.0012)
  tsfresh   0.9502  (-0.0185)
time 26.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: current best (clip ±3 + 30 robust SOM maps voting via vote_links, size=8, passes=100) with one change — each Ztr column weighted by w_j = min(1, MAD_j / median(MAD)) (computed after clipping, before vote_links) so heavy-tailed, low-robust-variation features are suppressed in the Manhattan distances.

Scores: official scorer on all five sets gave mean 0.8898 vs best 0.8944 (−0.0046, SE 0.0030; 17 children better / 27 worse). A local 2-set × 2-seed check beforehand also showed an exactly equal mean (0.9416 both). Per-set: autocorr +0.0012, rqa −0.0023, spectr −0.0023, mix −0.0012, tsfresh −0.0185.

Verdict: no gain, slightly worse, largest loss on tsfresh. Most likely reason (guess, partially supported): the heavy tails that define the downweighted columns carry genuine task signal in tsfresh, and the ±3 clip already controls outliers, so the extra MAD weighting discards informative columns rather than just unreliable ones; with ~50% of columns capped below full weight the Manhattan geometry simply loses useful dimensions. The current best method (unweighted clip + vote_links) stands.
