# Rank-normalize each map's co-association

Before averaging across the 30 maps, rank-normalize each map's co-association matrix individually. For each map's C_m, replace each entry C_m[i,j] by its rank among all entries in row i, divided by 432 (so values are in [0,1]). Then average the 30 rank-normalized matrices. This prevents any single map from dominating the average due to having a wider similarity range.

Why: Different maps produce co-association matrices with different scales depending on how peaked their node assignments are; rank normalization equalizes each map's contribution to the consensus, reducing variance from outlier maps.

## run_python Inspect vote_links, links, train_map implementations

```python
import movement_lab, inspect
print(inspect.getsource(movement_lab.vote_links))
print(inspect.getsource(movement_lab.links))
print(inspect.getsource(movement_lab.train_map))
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

def links(Z, W, manhattan=True):
    """How many samples have nodes i and j as their best and second-best node (either order).
    The 'connectivity matrix' of Tasdemir & Merenyi (2009): which nodes belong together
    according to the data, not according to the distance between prototypes."""
    two = np.argsort(dist(Z, W, manhattan), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T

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


```

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python Test rank-normalized vote: runtime and group count

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS

def rank_rows(C):
    R = np.empty_like(C, dtype=float)
    for i in range(C.shape[0]):
        row = C[i]
        vals, inv, counts = np.unique(row, return_inverse=True, return_counts=True)
        start = np.concatenate([[0.0], np.cumsum(counts)[:-1]])
        R[i] = (start + (counts - 1) / 2.0)[inv]
    return R / max(C.shape[1] - 1, 1)

def rank_vote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    n = len(Ztr)
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        Cr = rank_rows(C)                      # rank-normalize each map
        d = np.sqrt(np.maximum(Cr.sum(1), 1e-12))
        Q = Cr / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d2 = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import movement_lab as ml
X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1)
for f in folds[:1]:
    pass
# simple CV: use folds to mimic scorer? Instead just check runtime + group count on full data
Ztr, Zte = X[:300], X[300:]
t0 = time.time()
lab, gte = rank_vote(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1)
print("rank_vote time", round(time.time()-t0,1), "s; groups tr:", len(set(lab)), "gte:", len(set(gte)))

from movement_lab import dist
t0=time.time()
lab2, gte2 = ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
print("vote time", round(time.time()-t0,1))
```

```
script: scripts/step02.py
exit code: 1   time: 1.67 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_469/scripts/step02.py", line 39, in <module>
    lab, gte = rank_vote(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1)
               ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_469/scripts/step02.py", line 28, in rank_vote
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
                  ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^~~
ValueError: operands could not be broadcast together with shapes (132,300) (64,) 

```

## run_python Fixed rank_vote: runtime and group count

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS

def rank_rows(C):
    R = np.empty_like(C, dtype=float)
    for i in range(C.shape[0]):
        row = C[i]
        vals, inv, counts = np.unique(row, return_inverse=True, return_counts=True)
        start = np.concatenate([[0.0], np.cumsum(counts)[:-1]])
        R[i] = (start + (counts - 1) / 2.0)[inv]
    return R / max(C.shape[1] - 1, 1)

def rank_vote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    n = len(Ztr)
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        Cr = rank_rows(C)
        dd = np.sqrt(np.maximum(Cr.sum(1), 1e-12))
        Q = Cr / dd[:, None] / dd
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dv = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dv @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import movement_lab as ml
X, y, child = ml.load("autocorr")
Ztr, Zte = X[:300], X[300:]
t0 = time.time()
lab, gte = rank_vote(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1)
print("rank_vote time", round(time.time()-t0,1), "s; groups tr:", len(set(lab)), "gte:", len(set(gte)))
```

```
script: scripts/step03.py
exit code: 0   time: 1.66 s
--- stdout ---
rank_vote time 1.6 s; groups tr: 7 gte: 7

```

## run_python Local head-to-head on autocorr+spectr, seed 1

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import vote_links

def rank_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS
    n=len(Ztr)
    S,T=np.zeros((n,n)),np.zeros((len(Zte),n))
    for i in range(30):
        W=train_map(Ztr,1000*seed+i,8,passes=100)
        a,b=dist(Ztr,W).argmin(1),dist(Zte,W).argmin(1)
        C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        R=np.empty_like(C,dtype=float)
        for r in range(C.shape[0]):
            vals,inv,cnts=np.unique(C[r],return_inverse=True,return_counts=True)
            st=np.concatenate([[0.0],np.cumsum(cnts)[:-1]])
            R[r]=(st+(cnts-1)/2.0)[inv]
        R/=C.shape[1]-1
        dd=np.sqrt(np.maximum(R.sum(1),1e-12))
        Q=R/dd[:,None]/dd
        S+=Q[np.ix_(a,a)]/30
        T+=Q[np.ix_(b,a)]/30
    w,U,dv=top_vectors(S,7)
    lab,centres=kmeans(unit_rows(U),7,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/dv@U/w)
    return lab,((V[:,None]-centres[None])**2).sum(2).argmin(1)

def base_cluster(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

t0=time.time()
r=ml.score(rank_cluster, sets=("autocorr","spectr"), seeds=(1,))
print("rank:", r, round(time.time()-t0,1),"s")
t0=time.time()
b=ml.score(base_cluster, sets=("autocorr","spectr"), seeds=(1,))
print("base:", b, round(time.time()-t0,1),"s")
```

```
script: scripts/step04.py
exit code: 0   time: 33.89 s
--- stdout ---
rank: {'autocorr': 0.8912037037037037, 'spectr': 0.9814814814814815, 'mean': 0.9363425925925926} 17.3 s
base: {'autocorr': 0.8981481481481481, 'spectr': 0.9837962962962963, 'mean': 0.9409722222222222} 16.5 s

```

## run_python Head-to-head on seeds 2 and 3

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import vote_links, train_map, links, dist, top_vectors, kmeans, unit_rows

def rank_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    n=len(Ztr)
    S,T=np.zeros((n,n)),np.zeros((len(Zte),n))
    for i in range(30):
        W=train_map(Ztr,1000*seed+i,8,passes=100)
        a,b=dist(Ztr,W).argmin(1),dist(Zte,W).argmin(1)
        C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        R=np.empty_like(C,dtype=float)
        for r in range(C.shape[0]):
            vals,inv,cnts=np.unique(C[r],return_inverse=True,return_counts=True)
            st=np.concatenate([[0.0],np.cumsum(cnts)[:-1]])
            R[r]=(st+(cnts-1)/2.0)[inv]
        R/=C.shape[1]-1
        dd=np.sqrt(np.maximum(R.sum(1),1e-12))
        Q=R/dd[:,None]/dd
        S+=Q[np.ix_(a,a)]/30
        T+=Q[np.ix_(b,a)]/30
    w,U,dv=top_vectors(S,7)
    lab,centres=kmeans(unit_rows(U),7,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/dv@U/w)
    return lab,((V[:,None]-centres[None])**2).sum(2).argmin(1)

def base_cluster(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

t0=time.time()
r=ml.score(rank_cluster, sets=("autocorr","spectr"), seeds=(2,3))
print("rank:", r, round(time.time()-t0,1),"s")
b=ml.score(base_cluster, sets=("autocorr","spectr"), seeds=(2,3))
print("base:", b, round(time.time()-t0,1),"s")
```

```
script: scripts/step05.py
exit code: 0   time: 68.76 s
--- stdout ---
rank: {'autocorr': 0.8969907407407407, 'spectr': 0.9780092592592593, 'mean': 0.9375} 35.3 s
base: {'autocorr': 0.9050925925925926, 'spectr': 0.9791666666666666, 'mean': 0.9421296296296295} 68.7 s

```

## score Rank-normalize each map's co-association before averaging across 30 maps

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        # rank-normalize each map's co-association matrix (average ranks per row)
        R = np.empty_like(C, dtype=float)
        for r in range(C.shape[0]):
            vals, inv, cnts = np.unique(C[r], return_inverse=True, return_counts=True)
            st = np.concatenate([[0.0], np.cumsum(cnts)[:-1]])
            R[r] = (st + (cnts - 1) / 2.0)[inv]
        R /= C.shape[1] - 1
        d = np.sqrt(np.maximum(R.sum(1), 1e-12))
        Q = R / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w, U, dv = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dv @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8743, best so far 0.8944 on the same seeds: -0.0201 (standard error 0.0060; children better / worse: 18 / 30)
  rqa       0.6435  (+0.0058)
  autocorr  0.8981  (-0.0081)
  spectr    0.9792  (-0.0023)
  mix       0.9444  (-0.0336)
  tsfresh   0.9062  (-0.0625)
time 23.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built a rank-normalized variant of the 30-map vote: before averaging, each map's co-association matrix C_m (with the diagonal node-count boost) had every row replaced by its average ranks divided by (nodes-1), then the usual row/col normalization, averaging, spectral embedding and test assignment were kept identical to vote_links(maps=30, size=8, passes=100) with ±3 clipping. Local head-to-head (2 sets × 3 seeds) showed it consistently ~0.005 behind; the official scorer confirmed it clearly worse: mean 0.8743 vs best 0.8944 (−0.0201), worse on 4/5 sets (tsfresh −0.0625, mix −0.0336, autocorr −0.0081; rqa +0.0058). Reason: rank normalization destroys the magnitude information of the co-association — it flattens the difference between strongly and weakly linked node pairs and equalizes a map where all pairs are near-tied with one where assignments are confident and informative, so the consensus loses the sharp structure the count-based Q matrices carry. Not rescued further.
