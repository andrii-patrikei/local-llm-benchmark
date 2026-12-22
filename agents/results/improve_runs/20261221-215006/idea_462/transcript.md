# Adaptive ensemble size by feature-set stability

Before the ensemble, measure feature-set stability: for each of the five feature sets separately, run 5 quick maps (passes=50, size=8) and compute the mean adjusted Rand index between their co-association matrices. Use more maps for less stable feature sets: maps = 20 + round(30 * (1 - mean_ARI)). Cap at 50. Apply the same number of maps to all five sets within one call (use the minimum stability across sets to set one number). Everything else — clipping, size=8, passes=100, spectral reading, test placement — stays identical.

Why: The weak rqa feature set benefits from more ensemble maps to average out noise, while strong sets like autocorr converge with fewer. Adapting the ensemble size per call allocates computation where it reduces variance most, and the ARI proxy gives a label-free signal of how noisy the current features are.

## run_python Inspect vote_links and score signatures/sources

```python
import movement_lab, inspect
print(inspect.signature(movement_lab.vote_links))
print(inspect.getsource(movement_lab.vote_links))
print(inspect.getsource(movement_lab.score))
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


```

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python Test adaptive-map version on two feature sets, one seed

```python
import numpy as np, time
from movement_lab import train_map, dist, vote_links

def _ari(a, b):
    # adjusted rand index between two label vectors
    la, lb = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    n = len(a)
    M = np.zeros((la.max()+1, lb.max()+1))
    np.add.at(M, (la, lb), 1)
    sum_c = (M.sum(1)**2).sum(); sum_ij = (M**2).sum()
    r = M.sum(1); c = M.sum(0)
    sum_a = (r**2).sum(); sum_b = (c**2).sum()
    exp = sum_a * sum_b / (n*(n-1)) if n > 1 else 0
    maxv = (sum_a + sum_b) / 2
    return (sum_ij - exp) / (maxv - exp) if maxv > exp else 1.0

def stability(Ztr, seed):
    A = []
    for i in range(5):
        W = train_map(Ztr, 999983*seed + i, 8, passes=50)
        A.append(dist(Ztr, W).argmin(1))
    aris = [_ari(A[i], A[j]) for i in range(5) for j in range(i+1, 5)]
    return float(np.mean(aris))

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    s = stability(Ztr, seed)
    maps = int(np.clip(20 + round(30 * (1 - s)), 10, 50))
    return maps, vote_links(Ztr, Zte, seed, maps=maps, size=8, passes=100)

from movement_lab import load
for st in ("autocorr", "rqa"):
    X, y, child = load(st)
    n = len(y)
    from movement_lab import folds, standardize
    te = folds(child, 1, 9)[0]
    tr = np.setdiff1d(np.arange(n), te)
    t0 = time.time()
    maps, (gtr, gte) = cluster(*standardize(X[tr], X[te]), 1)
    print(st, "stability-based maps:", maps, "groups:", len(set(gtr)), "time %.1fs" % (time.time()-t0))
```

```
script: scripts/step02.py
exit code: 0   time: 4.04 s
--- stdout ---
autocorr stability-based maps: 32 groups: 7 time 2.1s
rqa stability-based maps: 33 groups: 7 time 1.8s

```

## run_python Check stability proxy values across all five feature sets

```python
import numpy as np
from movement_lab import train_map, dist, load, folds, standardize

def _ari(a, b):
    la, lb = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    n = len(a)
    M = np.zeros((la.max()+1, lb.max()+1)); np.add.at(M, (la, lb), 1)
    sum_ij = (M**2).sum(); r = M.sum(1); c = M.sum(0)
    sum_a = (r**2).sum(); sum_b = (c**2).sum()
    exp = sum_a*sum_b/(n*(n-1)); maxv = (sum_a+sum_b)/2
    return (sum_ij-exp)/(maxv-exp) if maxv > exp else 1.0

def stability(Ztr, seed):
    A = []
    for i in range(5):
        W = train_map(Ztr, 999983*seed+i, 8, passes=50)
        A.append(dist(Ztr, W).argmin(1))
    return float(np.mean([_ari(A[i], A[j]) for i in range(5) for j in range(i+1,5)]))

for st in ("rqa","autocorr","spectr","mix","tsfresh"):
    X, y, child = load(st)
    te = folds(child, 1, 9)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, _ = standardize(X[tr], X[te])
    s = stability(Ztr, 1)
    print(st, "ARI=%.3f -> maps=%d" % (s, int(np.clip(20+round(30*(1-s)),10,50))))
```

```
script: scripts/step03.py
exit code: 0   time: 0.79 s
--- stdout ---
rqa ARI=0.561 -> maps=33
autocorr ARI=0.585 -> maps=32
spectr ARI=0.536 -> maps=34
mix ARI=0.529 -> maps=34
tsfresh ARI=0.569 -> maps=33

```

## score Adaptive ensemble size from 5-quick-map ARI stability; maps 32-34 in practice

```python
import numpy as np
from movement_lab import train_map, dist, vote_links


def _ari(a, b):
    la, lb = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    n = len(a)
    M = np.zeros((la.max() + 1, lb.max() + 1))
    np.add.at(M, (la, lb), 1)
    sum_ij = (M ** 2).sum()
    sum_a = (M.sum(1) ** 2).sum()
    sum_b = (M.sum(0) ** 2).sum()
    exp = sum_a * sum_b / (n * (n - 1))
    maxv = (sum_a + sum_b) / 2
    return (sum_ij - exp) / (maxv - exp) if maxv > exp else 1.0


def _stability(Ztr, seed):
    """Mean ARI between best-node assignments of 5 quick maps."""
    A = []
    for i in range(5):
        W = train_map(Ztr, 999983 * seed + i, 8, passes=50)
        A.append(dist(Ztr, W).argmin(1))
    aris = [_ari(A[i], A[j]) for i in range(5) for j in range(i + 1, 5)]
    return float(np.mean(aris))


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    s = _stability(Ztr, seed)
    maps = int(np.clip(20 + round(30 * (1 - s)), 10, 50))
    return vote_links(Ztr, Zte, seed, maps=maps, size=8, passes=100)
```

```
mean 0.8942, best so far 0.8944 on the same seeds: -0.0002 (standard error 0.0011; children better / worse: 5 / 5)
  rqa       0.6354  (-0.0023)
  autocorr  0.9062  (+0.0000)
  spectr    0.9826  (+0.0012)
  mix       0.9792  (+0.0012)
  tsfresh   0.9676  (-0.0012)
time 28.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built an adaptive ensemble-size method: before voting, run 5 quick maps (size=8, passes=50), compute the mean adjusted Rand index between their best-node assignments, and set maps = 20 + round(30*(1-mean_ARI)), clipped to [10,50], then run vote_links with that count (clipping, size=8, passes=100 unchanged). Scored 0.8942 mean vs the best 0.8944 (SE 0.0011) — no improvement. Reason: the ARI stability proxy gives nearly the same value (~0.53-0.59) for all five feature sets, so the adaptive count is always 32-34, practically identical to the fixed 30 maps; the method adds ~5 quick maps of cost without differentiation. The premise that feature-set stability varies enough across sets to justify adaptive sizing does not hold for this ARI proxy (guess: with a different stability measure the spread might be larger, untested).
