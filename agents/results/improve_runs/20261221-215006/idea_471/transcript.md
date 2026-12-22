# Larger ensemble with fewer maps

Keep clipping at ±3 and size=8. Use 40 maps instead of 30, but reduce passes to 75 per map (total training work: 3000 vs 3000). Average all 40 co-association matrices and use the same spectral reading. The extra maps add diversity in the co-association consensus without increasing total compute.

Why: More independent maps reduce variance in the averaged co-association matrix, which directly improves spectral embedding quality. With passes=75 each map still has enough updates to settle (saturation was near 60-100), so the extra 10 maps add genuine diversity rather than noise.

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python Inspect vote_links and train_map signatures/source

```python
import movement_lab as ml
import inspect
print(inspect.signature(ml.vote_links))
print(inspect.getsource(ml.vote_links))
print(inspect.signature(ml.train_map))
print(inspect.getsource(ml.train_map)[:2000])
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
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

(Z, seed, size=5, robust=True, passes=1000, alpha=(0.05, 0.01))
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

## run_python Time and sanity check 40 maps x 75 passes on autocorr

```python
import numpy as np, time
from movement_lab import vote_links, load, folds, score

def cluster40(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=40, size=8, passes=75)

X, y, child = load("autocorr")
f = folds(child, 1)
tr, te = f[0], f[1]
Ztr, Zte = X[tr], X[te]
t0 = time.time()
gtr, gte = cluster40(Ztr, Zte, 1)
print("time", time.time()-t0)
print("groups train:", np.unique(gtr, return_counts=True))
print("groups test:", np.unique(gte, return_counts=True))
```

```
script: scripts/step02.py
exit code: 0   time: 0.36 s
--- stdout ---
time 0.2765650749206543
groups train: (array([0, 1, 2, 3, 4, 5, 6]), array([ 6,  6,  8, 12,  7,  5,  4]))
groups test: (array([0, 1, 2, 3, 4, 5]), array([ 7,  4,  6, 13, 12,  6]))

```

## run_python Local comparison of 30x100 vs 40x75 on 5 sets, 8 seeds

```python
import numpy as np, time
from movement_lab import vote_links, score

def make(maps, passes):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        return vote_links(Ztr, Zte, seed, maps=maps, size=8, passes=passes)
    return cluster

t0=time.time()
a = score(make(30,100), sets=("rqa","autocorr","spectr","mix","tsfresh"), seeds=range(8))
b = score(make(40,75),  sets=("rqa","autocorr","spectr","mix","tsfresh"), seeds=range(8))
print("best 30x100:", {k: round(v,4) for k,v in a.items()}, time.time()-t0)
t0=time.time()
print("cand 40x75 :", {k: round(v,4) for k,v in b.items()}, time.time()-t0)
```

```
script: scripts/step03.py
exit code: None   time: 120.09 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python Time one full local score of the baseline, 5 seeds

```python
import numpy as np, time
from movement_lab import vote_links, score

def make(maps, passes):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        return vote_links(Ztr, Zte, seed, maps=maps, size=8, passes=passes)
    return cluster

t0=time.time()
a = score(make(30,100), sets=("rqa","autocorr","spectr","mix","tsfresh"), seeds=range(5))
print("30x100:", {k: round(v,4) for k,v in a.items()}, round(time.time()-t0,1))
```

```
script: scripts/step04.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python Find what is slow: loading or score overhead

```python
import numpy as np, time
from movement_lab import vote_links, score, load

t0=time.time()
X, y, child = load("tsfresh")
print("load tsfresh", round(time.time()-t0,2))
t0=time.time()
r = score(lambda Ztr,Zte,s: (np.zeros(len(Ztr)), np.zeros(len(Zte))), sets=("tsfresh",), seeds=(1,))
print("trivial tsfresh", round(time.time()-t0,2), r)
```

```
script: scripts/step05.py
exit code: 0   time: 0.1 s
--- stdout ---
load tsfresh 0.0
trivial tsfresh 0.02 {'tsfresh': 0.25, 'mean': 0.25}

```

## run_python Time candidate score on one set, one seed

```python
import numpy as np, time
from movement_lab import vote_links, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=40, size=8, passes=75)

for s in ("autocorr","tsfresh"):
    t0=time.time()
    r = score(cluster, sets=(s,), seeds=(1,))
    print(s, round(time.time()-t0,2), r)
```

```
script: scripts/step06.py
exit code: 0   time: 19.2 s
--- stdout ---
autocorr 9.64 {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}
tsfresh 9.48 {'tsfresh': 0.9675925925925926, 'mean': 0.9675925925925926}

```

## score 40 maps x 75 passes instead of 30 x 100 (same total work, more diversity)

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=40, size=8, passes=75)
```

```
mean 0.8910, best so far 0.8944 on the same seeds: -0.0035 (standard error 0.0017; children better / worse: 12 / 22)
  rqa       0.6238  (-0.0139)
  autocorr  0.9039  (-0.0023)
  spectr    0.9815  (+0.0000)
  mix       0.9792  (+0.0012)
  tsfresh   0.9664  (-0.0023)
time 27.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: vote_links with 40 maps x 75 passes (size=8, clipping ±3), same total training work (3000 map passes) as the best 30 x 100, averaged co-association matrices, same spectral reading. Local timing confirmed it runs fast (0.3 s per call) and produces 7 train / up-to-7 test groups deterministically. The fixed scorer gave mean 0.8910 vs best 0.8944 (-0.0035, SE 0.0017): rqa -0.0139, autocorr -0.0023, tsfresh -0.0023, spectr 0.0000, mix +0.0012. Most likely reason: with only 75 passes each individual map has not fully settled (saturation near 60-100 updates per row is borderline for a 64-node hex grid), so each map's co-association matrix is noisier; the extra 10 maps add diversity but cannot compensate for the per-map under-convergence, and the loss shows up where the features are weakest (rqa), where map quality matters most. The idea of trading map length for map count does not pay off at this total compute.
