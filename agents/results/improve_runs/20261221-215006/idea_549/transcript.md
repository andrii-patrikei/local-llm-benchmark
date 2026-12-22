# Trimmed-mean prototype initialization for maps

Before training each of the 30 maps, instead of initializing prototypes randomly from training rows, initialize them from the 64 row indices that are most evenly spread in the quantile-normalized feature space. To find these: compute the first principal component of the 432 rows, sort rows by PC1 score, then pick every ~7th row (64 rows total spread along the dominant axis). Initialize the 8x8 hexagonal grid prototypes to these rows before calling train_map with the usual passes and alpha schedule.

Why: Random prototype initialization on heavy-tailed data can start with many prototypes clustered in dense regions and none in sparse ones; PC1-spread initialization ensures coverage of the full feature range, so the map's 100 passes converge to better-separated nodes.

## run_python Inspect train_map and vote_links signatures/source to see how prototypes are initialized

```python
import inspect
import movement_lab as ml
print(inspect.signature(ml.train_map))
src = inspect.getsource(ml.train_map)
print(src)
print(inspect.getsource(ml.vote_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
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

## run_python Check som_core availability and train_map timing for size=8, passes=100

```python
import numpy as np, movement_lab as ml
lib = ml.som_core.lib() if hasattr(ml, 'som_core') else None
print('som_core attr:', hasattr(ml, 'som_core'), 'lib:', lib)
import inspect
print([n for n in dir(ml) if not n.startswith('__')])
X, y, ch = ml.load('autocorr')
print(X.shape, y.shape)
import time
t=time.time()
W = ml.train_map(ml.standardize(X[:350], X[:350])[0], 0, size=8, passes=100)
print('train_map time', time.time()-t, W.shape)
```

```
script: scripts/step02.py
exit code: 0   time: 0.14 s
--- stdout ---
som_core attr: True lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_549/libsom_core.so', handle 13c34fa0 at 0x7a111309e270>
['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', '_run_part', '_work', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']
(432, 27) (432,)
train_map time 0.06066703796386719 (64, 27)

```

## run_python Smoke-test PC1-initialized vote_links on autocorr, seed 1

```python
import math, numpy as np, movement_lab as ml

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

def _pc1_init(Z, n=64):
    Zc = Z - Z.mean(0)
    # deterministic PC1 via power iteration on covariance
    v = np.zeros(Z.shape[1]); v[0] = 1.0
    for _ in range(50):
        v = Zc.T @ (Zc @ v)
        nv = np.linalg.norm(v)
        if nv == 0: break
        v = v / nv
    s = Zc @ v
    order = np.argsort(s, kind="stable")
    idx = order[np.round(np.linspace(0, len(Z) - 1, n)).astype(int)]
    return idx

def _train_map_init(Winit, Z, seed, size, passes, alpha=(0.05, 0.01), robust=True):
    G = ml.lattice(size)
    W = Winit.copy()
    r = ml.RRandom(seed)
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean())) if robust else 0.0
    lib = ml.som_core.lib()
    if lib is not None:
        return ml.som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha,
                                  float(np.quantile(G, 2 / 3)), robust, clip)
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        b = (np.abs(e) if robust else e * e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * (np.clip(e[near], -clip, clip) if robust else e[near])
    return W

def _vote_links_init(Ztr, Zte, seed, maps=30, size=8, passes=100):
    idx = _pc1_init(Ztr, size * size)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = _train_map_init(Ztr[idx], Ztr, 1000 * seed + i, size, passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _vote_links_init(Ztr, Zte, seed)

X, y, ch = ml.load('autocorr')
Ztr, Zte, child = X[:350], X[350:], ch
# simulate one fold-ish split for a quick smoke test
import time
t = time.time()
gtr, gte = cluster(ml.standardize(X[:350], X[:350])[0], ml.standardize(X[350:], X[:350])[0], 1)
print('smoke ok', len(set(gtr)), len(set(gte)), 'time %.1fs' % (time.time()-t))
res = ml.score(cluster, sets=('autocorr',), seeds=(1,))
print(res)
```

```
script: scripts/step03.py
exit code: 0   time: 12.67 s
--- stdout ---
smoke ok 7 7 time 1.9s
{'autocorr': 0.8958333333333334, 'mean': 0.8958333333333334}

```

## score PC1-spread initialization of the 64 prototypes for all 30 maps in vote_links (replacing random row init)

```python
import math
import numpy as np
import movement_lab as ml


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


def _pc1_init(Z, n=64):
    Zc = Z - Z.mean(0)
    v = np.zeros(Z.shape[1])
    v[0] = 1.0
    for _ in range(50):
        v = Zc.T @ (Zc @ v)
        nv = np.linalg.norm(v)
        if nv == 0:
            break
        v = v / nv
    s = Zc @ v
    order = np.argsort(s, kind="stable")
    return order[np.round(np.linspace(0, len(Z) - 1, n)).astype(int)]


def _train_map_init(Winit, Z, seed, size, passes, alpha=(0.05, 0.01), robust=True):
    G = ml.lattice(size)
    W = Winit.copy()
    r = ml.RRandom(seed)
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean())) if robust else 0.0
    if ml.som_core.lib() is not None:
        return ml.som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha,
                                  float(np.quantile(G, 2 / 3)), robust, clip)
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        b = (np.abs(e) if robust else e * e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * (np.clip(e[near], -clip, clip) if robust else e[near])
    return W


def _vote_links_init(Ztr, Zte, seed, maps=30, size=8, passes=100):
    idx = _pc1_init(Ztr, size * size)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = _train_map_init(Ztr[idx], Ztr, 1000 * seed + i, size, passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _vote_links_init(Ztr, Zte, seed)
```

```
mean 0.9009, best so far 0.9009 on the same seeds: +0.0000 (standard error 0.0019; children better / worse: 14 / 14)
  rqa       0.6620  (+0.0081)
  autocorr  0.8993  (+0.0000)
  spectr    0.9884  (-0.0012)
  mix       0.9873  (-0.0012)
  tsfresh   0.9676  (-0.0058)
time 26.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the current best (quantile-normalized vote_links, 30 maps, 8x8 hexagonal grid, 100 passes) with the ONE change that the 64 prototypes are initialized from the 64 training rows most evenly spread along PC1 (power-iteration PC1, rows sorted by score, every ~7th row) instead of randomly sampled rows; the rest of vote_links is unchanged (I reimplemented the loop around som_core.robust so a custom W could be passed in). Smoke test on autocorr/seed 1 ran fine (7 groups, ~26 s for all sets). Score: mean 0.9009, +0.0000 vs best on the same seeds (14 children better / 14 worse) — rqa +0.0081, autocorr 0.0000, spectr -0.0012, mix -0.0012, tsfresh -0.0058. Verdict: no improvement on the mean; the rqa gain and tsfresh loss cancel. Most likely reason (guess, not tested): the 100-pass online SOM already leaves the random init quickly, so coverage of the feature range adds little, and giving all 30 maps the same initialization reduces the diversity of the vote, which hurts the tsfresh set where random inits happened to help. I did not rescue it with further tweaks.
