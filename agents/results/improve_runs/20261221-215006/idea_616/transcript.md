# Larger ensemble with staggered initialization

Keep everything identical (qnorm clip=2.5, size=8, 100 passes) but increase to 50 maps. For diversity, initialize each map's prototypes not from the default random init inside train_map, but from random subsets of the training data: for map m, pick 64 random training rows (without replacement, seed offset seed*1000+m) as initial prototypes. Pass these as the W array to train_map (the function accepts prototypes as initial state). The 50 co-association matrices are averaged and read spectrally as before.

Why: The current 30 maps may converge to similar prototype configurations from similar random inits, so their co-association matrices are correlated and averaging adds little diversity. Data-driven initialization forces different maps to tile the feature space from different anchor points, decorrelating their link matrices and making the ensemble average more informative for spectral reading.

## read_file movement_lab.py

```
"""movement_lab: the real problem behind this project, small enough for agents.

81 children did 7 movement tasks with a motion sensor on the back (crawling twice): 648
segments. Patrikei et al. (2026), Acta Gymnica 56, e2026.004, described every segment by
27 features, in five versions (feature sets), trained a 5x5 self-organizing map on them
WITHOUT the task labels and cut the map into 7 groups. The better the groups match the
tasks for children the map has never seen, the better the method.

A method is a function that never sees a label:

    cluster(Ztr, Zte, seed) -> (group of each training row, group of each test row)

with at most 7 different groups (whole numbers from 0). score() names each group after its
most frequent task among the TRAINING children and counts the hits on the test children.

Only 54 children are in data/movement_dev.npz. The other 27 are kept apart for a final
test. train_map() draws its random numbers like R, so a seed gives the same map as the R
code of github.com/andrii-patrikei/movement_classification_v2026.

    from movement_lab import score, robust_map
    print(score(robust_map, seeds=range(3)))
"""
import multiprocessing
import os

import numpy as np

import som_core

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = ("rqa", "autocorr", "spectr", "mix", "tsfresh")
TASKS = {1: "shuttle run", 2: "crawling", 3: "cone shuffle run", 4: "ring collection run",
         5: "position change drill", 6: "hoops passing", 7: "bench jumping"}
GROUPS = 7


# data ---------------------------------------------------------------------------------

... [9929 characters cut] ...
e).argmin(1)]


METHODS = {f.__name__: f for f in (classical_map, robust_map, robust_links, vote_links, kmeans_7, spectral_7)}


# scoring ------------------------------------------------------------------------------
def name_groups(groups, y):
    """The most frequent task of every group (ties: the lower number)."""
    T = np.zeros((int(max(groups)) + 1, 8), int)
    np.add.at(T, (groups, y), 1)
    return T[:, 1:].argmax(1) + 1


def hits(gtr, gte, ytr, yte):
    """True for every test row whose group carries its task's name."""
    gtr, gte = np.asarray(gtr).astype(int), np.asarray(gte).astype(int)
    if len(gtr) != len(ytr) or len(gte) != len(yte):
        raise ValueError("cluster() must return one group for every row")
    if len(set(gtr) | set(gte)) > GROUPS or min(gtr.min(), gte.min()) < 0:
        raise ValueError(f"at most {GROUPS} groups, numbered from 0")
    name = np.append(name_groups(gtr, ytr), np.zeros(GROUPS, int))     # a group without training rows is wrong
    return name[np.minimum(gte, len(name) - 1)] == yte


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


_work = None


def _run_part(part):
    return _work(part)

```

## run_python check som_core and time pure-python SOM loop

```python
import movement_lab, numpy as np, time
print(hasattr(movement_lab, 'som_core'))
try:
    import som_core
    print('som_core lib:', som_core.lib())
except Exception as e:
    print('no som_core:', e)
# time a single map with pure python loop
Z = movement_lab.load('autocorr')[0][:432]
Z, _ = movement_lab.standardize(Z, Z)
G = movement_lab.lattice(8)
r = movement_lab.RRandom(1)
W = Z[[r.below(len(Z)) for _ in range(64)]].copy()
passes = 100
pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
r0 = float(np.quantile(G, 2/3))
t0 = time.time()
for s, i in enumerate(pick):
    f = s / len(pick)
    rad, a = r0 * (1 - f), 0.05 - (0.05 - 0.01) * f
    e = Z[i] - W
    b = np.abs(e).sum(1).argmin()
    near = G[b] <= (rad if rad >= 1 else 0.5)
    W[near] += np.clip(e[near], -clip, clip)
print('time per map:', time.time() - t0)
```

```
script: scripts/step01.py
exit code: 0   time: 0.56 s
--- stdout ---
True
som_core lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_616/libsom_core.so', handle fb9d1d0 at 0x7cac4a772270>
time per map: 0.47399091720581055

```

## run_python time compiled SOM update

```python
import movement_lab, numpy as np, time, som_core
Z = movement_lab.load('autocorr')[0][:432]
Z, _ = movement_lab.standardize(Z, Z)
G = movement_lab.lattice(8)
r = movement_lab.RRandom(1)
W = Z[[r.below(len(Z)) for _ in range(64)]].copy()
passes = 100
pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
r0 = float(np.quantile(G, 2/3))
t0 = time.time()
Wout = som_core.robust(W.copy(), np.ascontiguousarray(Z), G, pick, (0.05, 0.01), r0, True, clip)
print('som_core time:', time.time() - t0, Wout.shape)
```

```
script: scripts/step02.py
exit code: 0   time: 0.16 s
--- stdout ---
som_core time: 0.06455373764038086 (64, 27)

```

## run_python build 50-map staggered ensemble, test timing and groups

```python
import math, time
import numpy as np
import movement_lab

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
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

def _train_map_init(Z, W0, seed, size=8, passes=100):
    G = movement_lab.lattice(size)
    r = movement_lab.RRandom(seed)
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0 = float(np.quantile(G, 2 / 3))
    som = movement_lab.som_core
    if som.lib() is not None:
        return som.robust(W0.copy(), np.ascontiguousarray(Z), G, pick, (0.05, 0.01), r0, True, clip)
    W = W0.copy()
    for s, i in enumerate(pick):
        f = s / len(pick)
        rad, a = r0 * (1 - f), 0.05 - (0.05 - 0.01) * f
        e = Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += np.clip(e[near], -clip, clip)
    return W

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, n = 50, 8, len(Ztr)
    G = movement_lab.lattice(size)
    S = np.zeros((n, n)); T = np.zeros((len(Zte), n))
    rng = np.random.default_rng(seed * 1000 + 12345)
    for i in range(maps):
        W = _train_map_init(Ztr, Ztr[rng.choice(n, size * size, replace=False)], seed * 1000 + i, size, 100)
        a, b = movement_lab.dist(Ztr, W).argmin(1), movement_lab.dist(Zte, W).argmin(1)
        C = movement_lab.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = movement_lab.top_vectors(S, 7)
    lab, centres = movement_lab.kmeans(movement_lab.unit_rows(U), 7, seed)
    V = movement_lab.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X = movement_lab.load('autocorr')[0]
y = movement_lab.load('autocorr')[1]
Z, Zt = movement_lab.standardize(X, X)
t0 = time.time()
gtr, gte = cluster(Z, Zt, 1)
print('time', time.time() - t0, 'groups', sorted(set(gtr)), len(set(gte)))
print('train acc', movement_lab.hits(gtr, gte, y, y).mean())
```

```
script: scripts/step03.py
exit code: 0   time: 4.02 s
--- stdout ---
time 3.934757709503174 groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] 7
train acc 0.9027777777777778

```

## run_python quick accuracy check on autocorr seed 1

```python
import numpy as np, movement_lab, time
exec(open('scripts/step03.py').read().split("X = movement_lab.load")[0])
t0 = time.time()
res = movement_lab.score(cluster, sets=("autocorr",), seeds=(1,))
print(res, 'time', time.time() - t0)
```

```
script: scripts/step04.py
exit code: 0   time: 16.76 s
--- stdout ---
{'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481} time 16.6848726272583

```

## run_python compare current best on same set/seed

```python
import movement_lab, numpy as np, time
import best
t0=time.time()
print('best on autocorr seed1:', movement_lab.score(best.cluster, sets=("autocorr",), seeds=(1,)), time.time()-t0)
```

```
script: scripts/step05.py
exit code: 0   time: 10.28 s
--- stdout ---
best on autocorr seed1: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} 10.196208715438843

```

## score 50 maps (was 30), prototypes initialized from random 64-row training subsets instead of random init

```python
import math
import numpy as np
import movement_lab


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


def _train_map_init(Z, W0, seed, size=8, passes=100):
    """Robust online SOM started from given prototypes W0 (movement_lab's schedule)."""
    G = movement_lab.lattice(size)
    r = movement_lab.RRandom(seed)
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0 = float(np.quantile(G, 2 / 3))
    som = movement_lab.som_core
    if som.lib() is not None:
        return som.robust(W0.copy(), np.ascontiguousarray(Z), G, pick, (0.05, 0.01), r0, True, clip)
    W = W0.copy()
    for s, i in enumerate(pick):
        f = s / len(pick)
        rad, a = r0 * (1 - f), 0.05 - (0.05 - 0.01) * f
        e = Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += np.clip(e[near], -clip, clip)
    return W


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, n = 50, 8, len(Ztr)
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    rng = np.random.default_rng(seed * 1000 + 12345)
    for i in range(maps):
        W = _train_map_init(Ztr, Ztr[rng.choice(n, size * size, replace=False)],
                            seed * 1000 + i, size, 100)
        a, b = movement_lab.dist(Ztr, W).argmin(1), movement_lab.dist(Zte, W).argmin(1)
        C = movement_lab.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = movement_lab.top_vectors(S, 7)
    lab, centres = movement_lab.kmeans(movement_lab.unit_rows(U), 7, seed)
    V = movement_lab.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9000, best so far 0.9009 on the same seeds: -0.0009 (standard error 0.0015; children better / worse: 10 / 13)
  rqa       0.6516  (-0.0023)
  autocorr  0.9005  (+0.0012)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9711  (-0.0023)
time 46.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the staggered-init ensemble: qnorm clip 2.5 unchanged, 8x8 lattice, 100 passes, but 50 maps (up from 30) with prototypes initialized from 64 randomly chosen training rows (seed offset per map) instead of the default random init, co-association matrices averaged and read spectrally (own reimplementation of vote_links since train_map takes no W; used movement_lab.som_core.robust for the compiled update, with a pure-Python fallback). Quick check on autocorr seed 1: 0.898 vs 0.900 for the current best. Full score: mean 0.9000 vs best 0.9009 on the same seeds (-0.0009 ± 0.0015), per set -0.0023 rqa, +0.0012 autocorr, -0.0012 spectr, 0.0000 mix, -0.0023 tsfresh. Not an improvement — a wash slightly below the incumbent, so no rescue attempted. Likely reason (guess): the co-association signal saturates quickly; after 100 passes over 432 rows every map tiles the space similarly regardless of its anchor rows, so the link matrices stay correlated and going 30 -> 50 maps with data-driven inits adds no new spectral information, while the extra maps only dilute the average with the same structure.
