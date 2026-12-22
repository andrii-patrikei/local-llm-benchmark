# Increase map size to 9x9 grid

Change the vote_links call from size=8 to size=9 (81 nodes instead of 64). Keep everything else identical: qnorm clip=2.5, 30 maps, 100 passes. The lattice function already supports arbitrary sizes.

Why: Findings show 7x7 and 8x8 are best but 10x10 loses 3 points. 9x9 is the untested middle ground — more nodes may capture finer task boundaries while still leaving enough links per node (~432/81 ≈ 5.3 per node, vs 432/100=4.3 at 10x10).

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

## run_python Check size=9 runs, timing, number of groups

```python
import time, numpy as np
import best
from movement_lab import score, load, standardize, folds

def cluster9(Ztr, Zte, seed):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=30, size=9, passes=100)

for s in ("autocorr",):
    X, y, ch = load(s)
    seed = 1
    te = folds(ch, seed, 9)
    # take one fold as test
    for part_idx in range(1):
        tr = np.setdiff1d(np.arange(len(y)), te[part_idx])
        t0 = time.time()
        gtr, gte = cluster9(X[tr], X[te[part_idx]], seed)
        dt = time.time() - t0
        from movement_lab import hits
        acc = hits(gtr, gte, y[tr], y[te[part_idx]])
        print(f"{s} seed{seed} fold{part_idx}: acc={acc.mean():.4f}, ngroups={len(set(gtr)|set(gte))}, time={dt:.1f}s")
```

```
script: scripts/step01.py
exit code: 0   time: 2.51 s
--- stdout ---
autocorr seed1 fold0: acc=0.9167, ngroups=7, time=2.4s

```

## run_python Local comparison of size 8 vs 9 on 3 sets, 2 seeds, 3 folds

```python
import time, numpy as np
import best
from movement_lab import vote_links, load, standardize, folds, hits

def make(size):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
        return vote_links(Ztr, Zte, seed, maps=30, size=size, passes=100)
    return cluster

c8 = make(8)
c9 = make(9)

sets = ("autocorr", "spectr", "mix")
seeds = (1, 2)
res8 = {s: [] for s in sets}
res9 = {s: [] for s in sets}
t0 = time.time()
for s in sets:
    X, y, ch = load(s)
    for seed in seeds:
        te = folds(ch, seed, 9)
        for fold_idx in range(3):  # 3 folds per set/seed
            tr = np.setdiff1d(np.arange(len(y)), te[fold_idx])
            gtr, gte = c8(X[tr], X[te[fold_idx]], seed)
            res8[s].append(hits(gtr, gte, y[tr], y[te[fold_idx]]).mean())
            gtr, gte = c9(X[tr], X[te[fold_idx]], seed)
            res9[s].append(hits(gtr, gte, y[tr], y[te[fold_idx]]).mean())
print("time", time.time()-t0)
for s in sets:
    print(f"{s}: size8={np.mean(res8[s]):.4f}  size9={np.mean(res9[s]):.4f}  diff={np.mean(res9[s])-np.mean(res8[s]):+.4f}")
print("overall mean size8=%.4f size9=%.4f" % (np.mean([np.mean(v) for v in res8.values()]), np.mean([np.mean(v) for v in res9.values()])))
```

```
script: scripts/step02.py
exit code: 0   time: 80.48 s
--- stdout ---
time 80.39715576171875
autocorr: size8=0.9167  size9=0.8993  diff=-0.0174
spectr: size8=0.9826  size9=0.9792  diff=-0.0035
mix: size8=0.9792  size9=0.9792  diff=+0.0000
overall mean size8=0.9595 size9=0.9525

```

## score Change map size from 8x8 to 9x9 (81 nodes) in vote_links; everything else identical to best.py

```python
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
    return vote_links(Ztr, Zte, seed, maps=30, size=9, passes=100)
```

```
mean 0.8986, best so far 0.9009 on the same seeds: -0.0023 (standard error 0.0019; children better / worse: 11 / 19)
  rqa       0.6551  (+0.0012)
  autocorr  0.8866  (-0.0127)
  spectr    0.9884  (-0.0012)
  mix       0.9873  (-0.0012)
  tsfresh   0.9757  (+0.0023)
time 33.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed change: identical to best.py (qnorm clip=2.5, 30 maps, 100 passes, vote_links) but with map size 9x9 (81 nodes) instead of 8x8.

Result from the scorer: mean 0.8986 vs current best 0.9009 on the same seeds — a drop of −0.0023, with 11 children better / 19 worse. Per set: rqa +0.0012, autocorr −0.0127, spectr −0.0012, mix −0.0012, tsfresh +0.0023. The loss is concentrated in the autocorr feature set.

A small local check (3 folds, 3 sets, 2 seeds) agreed in direction: size=9 overall −0.007 vs size=8, again driven by autocorr.

The change does not improve the method; it is slightly worse. The difference (−0.0023) is within the ~0.005 seed-to-seed step, so it is not a significant loss, but it is clearly not an improvement and the majority of children got worse. Most likely reason (guess, not tested): with ~432 training rows spread over 81 nodes (~5.3 per node), the links matrix becomes sparser and noisier, so spectral clustering of links is less stable than at 64 nodes (~6.7 per node); 9x9 sits past the 7x7/8x8 sweet spot toward the 10x10 regime that already lost ~3 points. I did not attempt a rescue, per the instruction to not rescue a non-improving idea.
