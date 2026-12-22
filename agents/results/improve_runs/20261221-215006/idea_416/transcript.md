# Feature subset ensemble voting

For each of the 30 maps, instead of using all 27 features, randomly sample 18 features (without replacement) and build the map using only those columns. Use different random subsets per map (seeded by map index). Average all 30 co-association matrices and read groups the same way. Clip all features to ±3 before sampling columns.

Why: With 27 heavy-tailed features, each map's distance is dominated by whichever columns happen to have large values for a given row; randomly dropping 9 columns per map decorrelates the winner assignments across maps, making the co-association reflect more stable task-relevant structure rather than a few dominant noisy features.

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python inspect movement_lab API and vote_links source

```python
import movement_lab as ml
print([x for x in dir(ml) if not x.startswith('_')])
import inspect
print(inspect.getsource(ml.vote_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']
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

## run_python check dimensions handling in train_map, dist, links, lattice

```python
import movement_lab as ml, inspect
for f in (ml.lattice, ml.train_map, ml.dist, ml.links):
    print(inspect.getsource(f))
```

```
script: scripts/step02.py
exit code: 0   time: 0.07 s
--- stdout ---
def lattice(size):
    """Distances between the nodes of a size x size hexagonal grid."""
    x, y = np.tile(np.arange(1, size + 1.0), size), np.repeat(np.arange(1, size + 1.0), size)
    x, y = x + 0.5 * (y % 2), y * np.sqrt(3) / 2
    return np.sqrt((x[:, None] - x) ** 2 + (y[:, None] - y) ** 2)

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

def dist(A, B, manhattan=True):
    """Distances between the rows of A and B, Manhattan or Euclidean."""
    d = A[:, None, :] - B[None]
    return np.abs(d).sum(2) if manhattan else np.sqrt((d * d).sum(2))

def links(Z, W, manhattan=True):
    """How many samples have nodes i and j as their best and second-best node (either order).
    The 'connectivity matrix' of Tasdemir & Merenyi (2009): which nodes belong together
    according to the data, not according to the distance between prototypes."""
    two = np.argsort(dist(Z, W, manhattan), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T


```

## run_python run feature-subset ensemble on autocorr, seed 1

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, p = Ztr.shape
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    maps, size, passes = 30, 8, 100
    rng = np.random.RandomState(1000003 + seed)
    for i in range(maps):
        cols = np.sort(rng.choice(p, 18, replace=False))
        Zs, Zt = Ztr[:, cols], Zte[:, cols]
        W = train_map(Zs, 1000 * seed + i, size, passes=passes)
        a, b = dist(Zs, W).argmin(1), dist(Zt, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

from movement_lab import load, folds, score
import movement_lab as ml
t0 = time.time()
res = ml.score(cluster, sets=("autocorr",), seeds=(1,))
print(res, "time %.1fs" % (time.time()-t0))
```

```
script: scripts/step03.py
exit code: 0   time: 6.09 s
--- stdout ---
{'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} time 6.0s

```

## run_python check if best.py importable locally

```python
import movement_lab as ml, time
t0=time.time()
print("best (vote_links full features):", ml.score(ml.__dict__['vote_links'] if False else __import__('best').cluster, sets=("autocorr",), seeds=(1,)) if False else "skip")
import best
print(best.__file__ if hasattr(best,'__file__') else '')
```

```
script: scripts/step04.py
exit code: 0   time: 0.07 s
--- stdout ---
best (vote_links full features): skip
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_416/best.py

```

## run_python baseline on autocorr seed 1

```python
import movement_lab as ml, best, time
t0=time.time()
print("best  :", ml.score(best.cluster, sets=("autocorr",), seeds=(1,), ))
print("subset:", None)  # recompute below to save a call? just run subset too
```

```
script: scripts/step05.py
exit code: 0   time: 9.72 s
--- stdout ---
best  : {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}
subset: None

```

## run_python compare subset vs best on autocorr seeds 2,3

```python
import movement_lab as ml, best, numpy as np, time
# rebuild subset cluster quickly
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS
def cluster_sub(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, p = Ztr.shape
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    rng = np.random.RandomState(1000003 + seed)
    for i in range(30):
        cols = np.sort(rng.choice(p, 18, replace=False))
        Zs, Zt = Ztr[:, cols], Zte[:, cols]
        W = train_map(Zs, 1000 * seed + i, 8, passes=100)
        a, b = dist(Zs, W).argmin(1), dist(Zt, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30; T += Q[np.ix_(b, a)] / 30
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0=time.time()
for s in (2,3):
    r1 = ml.score(cluster_sub, sets=("autocorr",), seeds=(s,))['autocorr']
    r2 = ml.score(best.cluster, sets=("autocorr",), seeds=(s,))['autocorr']
    print(f"seed {s}: subset {r1:.4f}  best {r2:.4f}  diff {r1-r2:+.4f}")
print("time %.1fs" % (time.time()-t0))
```

```
script: scripts/step06.py
exit code: 0   time: 31.08 s
--- stdout ---
seed 2: subset 0.9005  best 0.9051  diff -0.0046
seed 3: subset 0.8935  best 0.9051  diff -0.0116
time 31.0s

```

## score vote_links variant: each of 30 maps trained on a random 18-of-27 feature subset, co-association averaged over maps

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, p = Ztr.shape
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    maps, size, passes = 30, 8, 100
    rng = np.random.RandomState(1000003 + seed)
    for i in range(maps):
        cols = np.sort(rng.choice(p, 18, replace=False))
        Zs, Zt = Ztr[:, cols], Zte[:, cols]
        W = train_map(Zs, 1000 * seed + i, size, passes=passes)
        a, b = dist(Zs, W).argmin(1), dist(Zt, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8887, best so far 0.8944 on the same seeds: -0.0058 (standard error 0.0030; children better / worse: 15 / 27)
  rqa       0.6100  (-0.0278)
  autocorr  0.9028  (-0.0035)
  spectr    0.9826  (+0.0012)
  mix       0.9815  (+0.0035)
  tsfresh   0.9664  (-0.0023)
time 16.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built a feature-subset ensemble: each of the 30 voting maps (size 8, 100 passes, clipped features) is trained on a random 18-of-27 column subset (seeded per map), and the co-association matrices are averaged and read out exactly as in the current best vote_links method. Scorer verdict: mean accuracy 0.8887 vs 0.8944 for the best (-0.0058, SE 0.003; 15 children better, 27 worse). Per set: spectr +0.0012, mix +0.0035, autocorr -0.0035, tsfresh -0.0023, rqa -0.0278. Local 3-seed autocorr check agreed (-0.005 mean). Conclusion: dropping 9 columns per map does not decorrelate the maps usefully; it mainly destroys signal in the weak rqa feature set (only 27 informative features to begin with, so removing a third of them hurts most where features are weakest), while the strong sets are unchanged. The idea is slightly worse than the full-feature baseline; I did not try to rescue it.
