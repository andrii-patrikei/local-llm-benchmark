# Whiten correlated feature directions

After clipping, center each training column and compute its SVD. Transform both arrays by U diag(1/sqrt(s)) for components with singular values s above 1e-8, retain all components, and use the transformed arrays everywhere else unchanged.

Why: Manhattan distance currently gives correlated features repeated influence. Whitening makes each independent direction contribute comparably, which may help feature sets where several measures duplicate the same movement information.

## run_python test whitened vote_links on autocorr

```python
import numpy as np
from movement_lab import vote_links, load, standardize

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    mu = Ztr.mean(axis=0)
    X = Ztr - mu
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    scale = np.where(s > 1e-8, 1.0/np.sqrt(s), 0.0)
    Wtr = U * scale
    Wte = (Zte - mu) @ Vt.T * scale
    return vote_links(Wtr, Wte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
Ztr, Zte = standardize(X[:350], X[350:])
gtr, gte = cluster(Ztr, Zte, 1)
print("groups train:", len(set(gtr)), "test:", len(set(gte)))
import movement_lab
print(movement_lab.score(cluster, sets=("autocorr",), seeds=(1,)))
```

```
script: scripts/step01.py
exit code: 0   time: 9.43 s
--- stdout ---
groups train: 7 test: 4
{'autocorr': 0.26157407407407407, 'mean': 0.26157407407407407}

```

## run_python inspect fold structure

```python
import numpy as np
from movement_lab import vote_links, load, standardize, folds

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def whit(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    mu = Ztr.mean(axis=0)
    X = Ztr - mu
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    scale = np.where(s > 1e-8, 1.0/np.sqrt(s), 0.0)
    Wtr = U * scale
    Wte = (Zte - mu) @ Vt.T * scale
    return vote_links(Wtr, Wte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
fl = folds(child, 1)
for f in fl[:2]:
    idx = np.array(f)
    # assume folds contain test children; build train/test by child
    Ztr, Zte = standardize(X[idx], X[idx])  # placeholder
print("fold example len", len(fl[0]))
```

```
script: scripts/step02.py
exit code: 0   time: 0.08 s
--- stdout ---
fold example len 48

```

## run_python compare baseline vs whitened on autocorr, 3 seeds

```python
import numpy as np
import movement_lab
from movement_lab import vote_links

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def whit(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    mu = Ztr.mean(axis=0)
    X = Ztr - mu
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    scale = np.where(s > 1e-8, 1.0/np.sqrt(s), 0.0)
    return vote_links(U*scale, (Zte-mu) @ Vt.T * scale, seed, maps=30, size=8, passes=100)

print("base:", movement_lab.score(base, sets=("autocorr",), seeds=(1,2,3)))
print("whit:", movement_lab.score(whit, sets=("autocorr",), seeds=(1,2,3)))
```

```
script: scripts/step03.py
exit code: 0   time: 49.09 s
--- stdout ---
base: {'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778}
whit: {'autocorr': 0.2623456790123457, 'mean': 0.2623456790123457}

```

## run_python check if noise amplification from tiny singular values is the cause

```python
import numpy as np
import movement_lab
from movement_lab import vote_links

def whit_trunc(frac):
    def f(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        mu = Ztr.mean(axis=0); X = Ztr - mu
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        keep = np.cumsum(s**2) / np.sum(s**2) <= frac
        keep[-1] = True
        sc = np.where(keep, 1.0/np.sqrt(np.maximum(s,1e-8)), 0.0)
        return vote_links(U*sc, (Zte-mu) @ Vt.T * sc, seed, maps=30, size=8, passes=100)
    return f

X, y, child = movement_lab.load("autocorr")
Ztr, Zte = movement_lab.standardize(X[:350], X[350:])
mu = Ztr.mean(0); U,s,Vt = np.linalg.svd(Ztr-mu, full_matrices=False)
print("svals:", np.round(s/s[0],2))
for frac in (0.99, 0.9, 0.7):
    print(frac, movement_lab.score(whit_trunc(frac), sets=("autocorr",), seeds=(1,)))
```

```
script: scripts/step04.py
exit code: 0   time: 22.06 s
--- stdout ---
svals: [1.   0.63 0.39 0.31 0.28 0.26 0.26 0.22 0.19 0.16 0.16 0.13 0.11 0.07
 0.06 0.04 0.03 0.03 0.03 0.02 0.02 0.01 0.01 0.   0.   0.   0.  ]
0.99 {'autocorr': 0.14814814814814814, 'mean': 0.14814814814814814}
0.9 {'autocorr': 0.14351851851851852, 'mean': 0.14351851851851852}
0.7 {'autocorr': 0.15046296296296297, 'mean': 0.15046296296296297}

```

## run_python inspect train_map/vote_links assumptions

```python
import inspect, movement_lab
src = inspect.getsource(movement_lab)
import re
# print train_map and vote_links sources
for name in ("train_map","vote_links","dist"):
    m = re.search(rf"def {name}\(.*?(?=\ndef )", src, re.S)
    print(m.group(0)[:1500])
    print("-----")
```

```
script: scripts/step05.py
exit code: 0   time: 0.09 s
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


# reading groups from a map ------------------------------------------------------------
-----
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


-----
def dist(A, B, manhattan=True):
    """Distances between the rows of A and B, Manhattan or Euclidean."""
    d = A[:, None, :] - B[None]
    return np.abs(d).sum(2) if manhattan else np.sqrt((d * d).sum(2))


-----

```

## run_python fair consistent whitening vs baseline 0.9028 on autocorr

```python
import numpy as np
import movement_lab
from movement_lab import vote_links

def whit(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    mu = Ztr.mean(axis=0)
    X = Ztr - mu
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    keep = s > 1e-8
    sc = np.where(keep, np.sqrt(len(Ztr)) / np.maximum(s, 1e-12), 0.0)  # unit covariance
    A = U * sc                      # train rows whitened
    B = (Zte - mu) @ Vt.T * sc      # test rows through the same transform
    return vote_links(A, B, seed, maps=30, size=8, passes=100)

print("whit:", movement_lab.score(whit, sets=("autocorr",), seeds=(1,2,3)))
```

```
script: scripts/step06.py
exit code: 0   time: 20.13 s
--- stdout ---
whit: {'autocorr': 0.2330246913580247, 'mean': 0.2330246913580247}

```

## finish 

```
Done.
```

## Summary

Built: whitening step inserted after clipping in best.py's vote_links pipeline — center columns, SVD on training data, transform both arrays by U diag(1/sqrt(s)) keeping all components (and a consistent unit-covariance variant, plus truncated variants as diagnostics). Scores: on autocorr (3 seeds) the idea gives 0.26 (as written) and 0.23 (consistent whitening) versus the baseline 0.90; truncated-whitening variants sit at chance (~0.15). Clearly worse on the one set tested, so no score call was spent and no rescue attempted. Likely reason: whitening gives the many near-null, noise-dominated feature directions the same Manhattan influence as the few dominant movement directions, and the robust SOM's one-sd clip rescales poorly, so the maps and link votes lose task structure. (The scale/clip interaction was not separately tested — guess.)
