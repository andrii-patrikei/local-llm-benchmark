# Weighted test placement by co-association group density

After vote_links produces gtr and gte, compute for each test row j the fraction of its top-20 most similar training rows (by Manhattan distance on qnorm features) that belong to each group g. Assign j to the group with the highest fraction. Use a soft variant: weight each training row's vote by 1/(1+rank) in its sorted distance to j, then take group-wise weighted sums.

Why: The spectral assignment in vote_links uses eigenvector projection which can be noisy for boundary rows; local density voting directly measures which group's training rows are nearest in feature space, complementing the global spectral structure.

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

## run_python Check function signatures and folder contents

```python
import inspect, movement_lab as ml
print(inspect.signature(ml.vote_links))
print(inspect.signature(ml.dist))
print(inspect.signature(ml.score))
import os
print([f for f in os.listdir('.') if not f.startswith('.')])
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
(Ztr, Zte, seed, maps=10, size=5, passes=200)
(A, B, manhattan=True)
(cluster, sets=('rqa', 'autocorr', 'spectr', 'mix', 'tsfresh'), seeds=range(0, 3), k=9, jobs=None)
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']

```

## run_python Test weighted kNN test-placement variant vs baseline on autocorr, seed 1

```python
import time, math
import numpy as np
from movement_lab import vote_links, dist, score
import best

def variant(Ztr, Zte, seed, K=20):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, manhattan=True)
    K = min(K, D.shape[1])
    order = np.argsort(D, axis=1, kind="stable")[:, :K]
    w = 1.0 / (1.0 + np.arange(1, K + 1))
    G = gtr[order]
    ng = int(gtr.max()) + 1
    scores = np.zeros((D.shape[0], ng))
    rows = np.arange(D.shape[0])
    for i in range(K):
        scores[rows, G[:, i]] += w[i]
    gte = scores.argmax(1)
    return gtr, gte

t0 = time.time()
r_base = score(best.cluster, sets=("autocorr",), seeds=(1,))
print("base", r_base, round(time.time()-t0,1))

t0 = time.time()
r_var = score(variant, sets=("autocorr",), seeds=(1,))
print("var ", r_var, round(time.time()-t0,1))
```

```
script: scripts/step02.py
exit code: 0   time: 19.59 s
--- stdout ---
base {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} 9.8
var  {'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778} 9.7

```

## run_python Read score internals to replicate accuracy cheaply

```python
import inspect, movement_lab as ml
src = inspect.getsource(ml.score)
print(src)
print(inspect.getsource(ml.hits))
print(inspect.getsource(ml.folds))
```

```
script: scripts/step03.py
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

def hits(gtr, gte, ytr, yte):
    """True for every test row whose group carries its task's name."""
    gtr, gte = np.asarray(gtr).astype(int), np.asarray(gte).astype(int)
    if len(gtr) != len(ytr) or len(gte) != len(yte):
        raise ValueError("cluster() must return one group for every row")
    if len(set(gtr) | set(gte)) > GROUPS or min(gtr.min(), gte.min()) < 0:
        raise ValueError(f"at most {GROUPS} groups, numbered from 0")
    name = np.append(name_groups(gtr, ytr), np.zeros(GROUPS, int))     # a group without training rows is wrong
    return name[np.minimum(gte, len(name) - 1)] == yte

def folds(child, seed, k=9):
    """k lists of rows; the children are dealt to the folds, so no child is in two of them."""
    names = list(dict.fromkeys(child))
    fold = {names[c]: i % k for i, c in enumerate(RRandom(seed).shuffled(len(names)))}
    f = np.array([fold[c] for c in child])
    return [np.where(f == i)[0] for i in range(k)]


```

## run_python Compare K and soft vs hard weighting on autocorr+spectr, reusing one map per fold

```python
import numpy as np, time
from movement_lab import vote_links, dist, load, folds, standardize, name_groups, GROUPS
from best import _qnorm

def knn_assign(Qtr, Qte, gtr, K, soft=True):
    D = dist(Qte, Qtr, manhattan=True)
    K = min(K, D.shape[1])
    order = np.argsort(D, axis=1, kind="stable")[:, :K]
    w = (1.0/(1.0+np.arange(1, K+1))) if soft else np.ones(K)
    G = gtr[order]
    ng = int(gtr.max())+1
    scores = np.zeros((D.shape[0], ng))
    rows = np.arange(D.shape[0])
    for i in range(K):
        scores[rows, G[:, i]] += w[i]
    return scores.argmax(1)

Ks = (5, 10, 20, 40, 80)
acc = {(s, k, soft): [] for s in ("autocorr","spectr") for k in Ks for soft in (True, False)}
acc[("all","vl",True)] = []
t0 = time.time()
for s in ("autocorr", "spectr"):
    X, y, child = load(s)
    for seed in (1, 2):
        for te in folds(child, seed, 9):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Qtr, Qte = _qnorm(X[tr], X[te], 2.5)
            gtr, gte_vl = vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)
            name = np.append(name_groups(gtr, y[tr]), np.zeros(GROUPS, int))
            acc[("all","vl",True)].append(float((name[np.minimum(gte_vl, len(name)-1)] == y[te]).mean()))
            for K in Ks:
                for soft in (True, False):
                    gte = knn_assign(Qtr, Qte, gtr, K, soft)
                    acc[(s,K,soft)].append(float((name[np.minimum(gte, len(name)-1)] == y[te]).mean()))
print("time", round(time.time()-t0,1))
print("vote_links gte:", round(np.mean(acc[("all","vl",True)]), 4))
for s in ("autocorr","spectr"):
    line = " ".join(f"K={K}:{np.mean(acc[(s,K,True)]):.4f}/{np.mean(acc[(s,K,False)]):.4f}" for K in Ks)
    print(s, "soft/hard:", line)
allsoft = {K: np.mean([acc[(s,K,True)] for s in ("autocorr","spectr")]) for K in Ks}
allhard = {K: np.mean([acc[(s,K,False)] for s in ("autocorr","spectr")]) for K in Ks}
print("mean soft:", {K: round(v,4) for K,v in allsoft.items()})
print("mean hard:", {K: round(v,4) for K,v in allhard.items()})
```

```
script: scripts/step04.py
exit code: 0   time: 73.23 s
--- stdout ---
time 73.2
vote_links gte: 0.9433
autocorr soft/hard: K=5:0.9005/0.8981 K=10:0.9039/0.9086 K=20:0.9016/0.9062 K=40:0.9028/0.8958 K=80:0.8993/0.8507
spectr soft/hard: K=5:0.9896/0.9861 K=10:0.9861/0.9838 K=20:0.9873/0.9803 K=40:0.9861/0.9711 K=80:0.9861/0.9433
mean soft: {5: np.float64(0.945), 10: np.float64(0.945), 20: np.float64(0.9444), 40: np.float64(0.9444), 80: np.float64(0.9427)}
mean hard: {5: np.float64(0.9421), 10: np.float64(0.9462), 20: np.float64(0.9433), 40: np.float64(0.9334), 80: np.float64(0.897)}

```

## run_python Same-seed (seed 1) baseline vs K=20 soft kNN placement on all five sets

```python
import numpy as np, time
from movement_lab import vote_links, dist, load, folds, name_groups, GROUPS, SETS
from best import _qnorm

def knn_assign(Qtr, Qte, gtr, K=20, soft=True):
    D = dist(Qte, Qtr, manhattan=True)
    K = min(K, D.shape[1])
    order = np.argsort(D, axis=1, kind="stable")[:, :K]
    w = (1.0/(1.0+np.arange(1, K+1))) if soft else np.ones(K)
    G = gtr[order]
    ng = int(gtr.max())+1
    scores = np.zeros((D.shape[0], ng))
    rows = np.arange(D.shape[0])
    for i in range(K):
        scores[rows, G[:, i]] += w[i]
    return scores.argmax(1)

res = {s: {"vl": [], "knn": []} for s in SETS}
t0 = time.time()
for s in SETS:
    X, y, child = load(s)
    for te in folds(child, 1, 9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Qtr, Qte = _qnorm(X[tr], X[te], 2.5)
        gtr, gte_vl = vote_links(Qtr, Qte, 1, maps=30, size=8, passes=100)
        name = np.append(name_groups(gtr, y[tr]), np.zeros(GROUPS, int))
        res[s]["vl"].append(float((name[np.minimum(gte_vl, len(name)-1)] == y[te]).mean()))
        gte = knn_assign(Qtr, Qte, gtr, 20, True)
        res[s]["knn"].append(float((name[np.minimum(gte, len(name)-1)] == y[te]).mean()))
print("time", round(time.time()-t0,1))
mv = mk = 0.0
for s in SETS:
    v, k = np.mean(res[s]["vl"]), np.mean(res[s]["knn"])
    mv += v; mk += k
    print(f"{s:9s} vl={v:.4f} knn={k:.4f} diff={k-v:+.4f}")
print(f"mean     vl={mv/5:.4f} knn={mk/5:.4f} diff={(mk-mv)/5:+.4f}")
```

```
script: scripts/step05.py
exit code: 0   time: 91.01 s
--- stdout ---
time 90.9
rqa       vl=0.6597 knn=0.6644 diff=+0.0046
autocorr  vl=0.9005 knn=0.9028 diff=+0.0023
spectr    vl=0.9907 knn=0.9884 diff=-0.0023
mix       vl=0.9884 knn=0.9815 diff=-0.0069
tsfresh   vl=0.9769 knn=0.9745 diff=-0.0023
mean     vl=0.9032 knn=0.9023 diff=-0.0009

```

## score Replace vote_links spectral test placement with top-20 rank-weighted kNN group vote on qnorm features (idea as stated)

```python
import math
import numpy as np
from movement_lab import vote_links, dist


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
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, manhattan=True)
    K = min(20, D.shape[1])
    order = np.argsort(D, axis=1, kind="stable")[:, :K]
    w = 1.0 / (1.0 + np.arange(1, K + 1))
    G = gtr[order]
    ng = int(gtr.max()) + 1
    scores = np.zeros((D.shape[0], ng))
    rows = np.arange(D.shape[0])
    for i in range(K):
        scores[rows, G[:, i]] += w[i]
    return gtr, scores.argmax(1)
```

```
mean 0.8988, best so far 0.9009 on the same seeds: -0.0021 (standard error 0.0027; children better / worse: 11 / 14)
  rqa       0.6528  (-0.0012)
  autocorr  0.8981  (-0.0012)
  spectr    0.9873  (-0.0023)
  mix       0.9815  (-0.0069)
  tsfresh   0.9745  (+0.0012)
time 30.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea literally: qnorm features (clip 2.5) + vote_links(30 maps, size 8) for the training groups gtr, then replaced vote_links' spectral test placement with a weighted kNN placement — for each test row, the top-20 nearest training rows by Manhattan distance vote for their groups with weight 1/(1+rank), argmax wins. Tested locally first (reusing one map per fold): on autocorr+spectr over seeds 1-2 the kNN vote tied vote_links (0.9444 vs 0.9433), and on all five sets at seed 1 it was -0.0009 (gains on rqa +0.0046 and autocorr +0.0023, losses on spectr/mix/tsfresh). K was insensitive (5-40 all equal, 80 clearly worse). The fixed scorer: mean 0.8988 vs best 0.9009 (-0.0021, SE 0.0027, 11/14 children better/worse) — no improvement, slightly worse on the strong sets (mix -0.0069). Most likely reason (guess): vote_links' spectral assignment already exploits the global co-association structure and is near ceiling on 4 of 5 feature sets; the local top-20 density vote throws that global information away, so it can only help on the weak sets (rqa/autocorr) by a margin smaller than the damage on mix/spectr. The idea as stated does not beat the current best.
