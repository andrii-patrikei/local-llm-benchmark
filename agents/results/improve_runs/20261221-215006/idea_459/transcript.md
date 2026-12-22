# MAD-based robust feature clipping

Replace the fixed ±3 clip with per-feature robust clipping. For each column of the training array Ztr, compute the median and the median absolute deviation (MAD). Clip each column of Ztr and Zte to [median - 3*1.4826*MAD, median + 3*1.4826*MAD]. This adapts the clip boundary to each feature's actual spread instead of a global ±3, so heavy-tailed features in rqa don't get over-clipped while well-behaved features in autocorr retain more of their dynamic range. Apply this before any map training, link computation, or test placement.

Why: The ±3 clip assumes standard-normal-like scale; MAD-based clipping adapts per feature so that features with genuinely wide spread aren't crushed and features with narrow spread aren't left noisy, improving the Manhattan distances that drive winner assignment and link structure.

## run_python Look at movement_lab module basics

```python
import movement_lab, inspect
print(movement_lab.__file__)
src = inspect.getsource(movement_lab)
print(src[:3000])
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_459/movement_lab.py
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
def load(name, path=None):
    """(X, y, child) of one feature set: X (n x 27), y task 1..7, child names."""
    if path is None:
        path = next(p for p in ("movement_dev.npz", os.path.join(HERE, "movement_dev.npz"),
                                os.path.join(HERE, "data", "movement_dev.npz")) if os.path.exists(p))
    with np.load(path) as f:
        return f["X_" + name], f["y"], f["child"]


def standardize(A, B):
    """Both parts scaled with the mean and sd of A (the training part)."""
    mu, sd = A.mean(0), A.std(0, ddof=1)
    sd[~np.isfinite(sd) | (sd == 0)] = 1
    return np.ascontiguousarray((A - mu) / sd), np.ascontiguousarray((B - mu) / sd)


class RRandom:
    """set.seed(), runif() and sample() of R 3.6 and later."""

    def __init__(self, seed):
        x, v = seed & 0xFFFFFFFF, []
        for _ in range(50):
            x = (69069 * x + 1) & 0xFFFFFFFF
        for _ in range(625):
            x = (69069 * x + 1) & 0xFFFFFFFF
            v.append(x)
        self.rs = np.random.RandomState()
        self.rs.set_state(("MT19937", np.array(v[1:], np.uint32), 624))

    def runif(self, n):
        return self.rs.randint(0, 2 ** 32, size=n, dtype=np.uint32) * 2.3283064365386963e-10

    def below(self, n):
        """a random whole number 0..n-1"""
        bits = int(np.ceil(np.log2(n)))
        while True:
            v = 0
            for _ in range(0, bits

```

## run_python List working folder

```python
import os
print(os.listdir('.'))
```

```
script: scripts/step02.py
exit code: 0   time: 0.03 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']

```

## run_python Inspect vote_links, score, folds

```python
import movement_lab, inspect
src = inspect.getsource(movement_lab)
i = src.find('def vote_links')
print(src[i:i+1500])
print('-----')
j = src.find('def score')
print(src[j:j+1500])
print('-----')
k = src.find('def folds')
print(src[k:k+800])
```

```
script: scripts/step03.py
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


def kmeans_7(Ztr, Zte, seed):
    """No map at all: k-means with 7 groups."""
    lab, C = kmeans(Ztr, GROUPS, seed, starts=10)
    return lab, dist(Zte, C, False).argmin(1)


def spectral_7(Ztr, Zte, seed, neighbours=10):
    """No map at all: spectral clustering of the segments (features limited to 3 sd)."""
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    D = dist(A, A, False)
    near = np.zeros_like(D)
    np.put_along_axis(near, np.argsort(D, 1)[:, :neighbours], 1, 1)
    lab, _ = kmeans(top_vectors((near + near.T) / 2, GROU
-----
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

-----
def folds(child, seed, k=9):
    """k lists of rows; the children are dealt to the folds, so no child is in two of them."""
    names = list(dict.fromkeys(child))
    fold = {names[c]: i % k for i, c in enumerate(RRandom(seed).shuffled(len(names)))}
    f = np.array([fold[c] for c in child])
    return [np.where(f == i)[0] for i in range(k)]


# the map ------------------------------------------------------------------------------
def lattice(size):
    """Distances between the nodes of a size x size hexagonal grid."""
    x, y = np.tile(np.arange(1, size + 1.0), size), np.repeat(np.arange(1, size + 1.0), size)
    x, y = x + 0.5 * (y % 2), y * np.sqrt(3) / 2
    return np.sqrt((x[:, None] - x) ** 2 + (y[:, None] - y) ** 2)


def dist(A, B, manhattan=True):
    """Distances between the row

```

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python Test MAD clipping on rqa, one seed, one fold

```python
import time
import numpy as np
from movement_lab import score, load, folds, standardize, vote_links

def mad_clip(A, B, k=3.0):
    med = np.median(A, axis=0)
    mad = np.median(np.abs(A - med), axis=0)
    sd = 1.4826 * mad
    sd[sd < 1e-9] = 1.0
    lo, hi = med - k * sd, med + k * sd
    return np.clip(A, lo, hi), np.clip(B, lo, hi)

def cluster_mad(Ztr, Zte, seed):
    Ztr, Zte = mad_clip(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def cluster_base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("rqa")
names = list(dict.fromkeys(child))
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

# quick look at what MAD clipping does to boundaries (short summary)
med = np.median(Ztr, 0)
mad = 1.4826 * np.median(np.abs(Ztr - med), 0)
lo, hi = med - 3*mad, med + 3*mad
print("lo range: %.1f..%.1f  hi range: %.1f..%.1f" % (lo.min(), lo.max(), hi.min(), hi.max()))
print("frac rows clipped per col: ", np.round(np.mean((Ztr<lo)|(Ztr>hi), 0), 2))

t0 = time.time()
gtr, gte = cluster_mad(Ztr, Zte, 1)
print("mad cluster time %.1fs, groups: %s" % (time.time()-t0, np.unique(np.concatenate([gtr,gte]))))

# compare accuracy on this fold for both
from movement_lab import hits
h_base = hits(*cluster_base(Ztr, Zte, 1), y[tr], y[te])
h_mad = hits(*cluster_mad(Ztr, Zte, 1), y[tr], y[te])
print("base hits:", h_base, " mad hits:", h_mad)
```

```
script: scripts/step04.py
exit code: 0   time: 4.99 s
--- stdout ---
lo range: -3.6..-0.6  hi range: 0.0..3.7
frac rows clipped per col:  [0.02 0.   0.19 0.13 0.03 0.11 0.13 0.13 0.15 0.06 0.05 0.04 0.05 0.17
 0.03 0.06 0.22 0.05 0.05 0.   0.15 0.   0.07 0.21 0.2  0.2  0.18]
mad cluster time 1.7s, groups: [0 1 2 3 4 5 6]
base hits: [False  True  True  True  True  True False  True  True  True False False
  True False False  True  True  True False  True  True  True False False
  True  True False  True  True False False False  True  True  True  True
  True  True False  True  True  True False  True  True False False  True]  mad hits: [ True  True False  True  True  True False  True  True  True False  True
 False False False  True  True  True False  True  True  True False False
  True  True False  True False False False  True  True  True False  True
  True False False  True  True  True False  True  True False False  True]

```

## run_python Compare base vs MAD clipping on rqa, 3 seeds

```python
import time
import numpy as np
from movement_lab import score, vote_links

def mad_clip(A, B, k=3.0):
    med = np.median(A, axis=0)
    mad = 1.4826 * np.median(np.abs(A - med), axis=0)
    mad[mad < 1e-9] = 1.0
    lo, hi = med - k * mad, med + k * mad
    return np.clip(A, lo, hi), np.clip(B, lo, hi)

def cluster_mad(Ztr, Zte, seed):
    Ztr, Zte = mad_clip(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def cluster_base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0 = time.time()
r_base = score(cluster_base, sets=("rqa",), seeds=range(3))
print("base rqa:", r_base, "time %.0fs" % (time.time()-t0))
t0 = time.time()
r_mad = score(cluster_mad, sets=("rqa",), seeds=range(3))
print("mad  rqa:", r_mad, "time %.0fs" % (time.time()-t0))
```

```
script: scripts/step05.py
exit code: 0   time: 46.33 s
--- stdout ---
base rqa: {'rqa': 0.6381172839506173, 'mean': 0.6381172839506173} time 22s
mad  rqa: {'rqa': 0.5817901234567902, 'mean': 0.5817901234567902} time 24s

```

## run_python Confirm on autocorr; diagnose tight MAD bounds

```python
import time
import numpy as np
from movement_lab import score, vote_links

def mad_clip(A, B, k=3.0):
    med = np.median(A, axis=0)
    mad = 1.4826 * np.median(np.abs(A - med), axis=0)
    mad[mad < 1e-9] = 1.0
    lo, hi = med - k * mad, med + k * mad
    return np.clip(A, lo, hi), np.clip(B, lo, hi)

def cluster_mad(Ztr, Zte, seed):
    Ztr, Zte = mad_clip(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def cluster_base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0 = time.time()
r_base = score(cluster_base, sets=("autocorr",), seeds=range(3))
print("base autocorr:", r_base["autocorr"], "time %.0fs" % (time.time()-t0))
t0 = time.time()
r_mad = score(cluster_mad, sets=("autocorr",), seeds=range(3))
print("mad  autocorr:", r_mad["autocorr"], "time %.0fs" % (time.time()-t0))

# diagnostic: how tight do MAD bounds get on rqa vs the +-3 clip
from movement_lab import load, standardize
X, y, child = load("rqa")
Ztr, _ = standardize(X, X)
med = np.median(Ztr, 0); mad = 1.4826*np.median(np.abs(Ztr-med),0)
lo, hi = med-3*mad, med+3*mad
width = hi-lo
print("MAD bound widths: min %.2f med %.2f max %.2f ; cols with width<2: %d" % (width.min(), np.median(width), width.max(), (width<2).sum()))
print("cols where MAD hi < 1 (crushed):", int((hi<1).sum()), "; MAD lo > -1:", int((lo>-1).sum()))
```

```
script: scripts/step06.py
exit code: 0   time: 52.67 s
--- stdout ---
base autocorr: 0.9012345679012346 time 26s
mad  autocorr: 0.908179012345679 time 26s
MAD bound widths: min 0.65 med 3.79 max 7.20 ; cols with width<2: 8
cols where MAD hi < 1 (crushed): 12 ; MAD lo > -1: 3

```

## score MAD-based per-feature clipping (median-centered, 3*1.4826*MAD) instead of fixed +-3 clip, then vote_links as in best

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    med = np.median(Ztr, axis=0)
    mad = 1.4826 * np.median(np.abs(Ztr - med), axis=0)
    mad[mad < 1e-9] = 1.0
    lo, hi = med - 3.0 * mad, med + 3.0 * mad
    Ztr, Zte = np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8817, best so far 0.8944 on the same seeds: -0.0127 (standard error 0.0039; children better / worse: 12 / 36)
  rqa       0.5799  (-0.0579)
  autocorr  0.9016  (-0.0046)
  spectr    0.9873  (+0.0058)
  mix       0.9815  (+0.0035)
  tsfresh   0.9583  (-0.0104)
time 25.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: replaced the fixed ±3 clip in the current best method (vote_links, maps=30, size=8, passes=100) with per-feature MAD-based clipping — each column of Ztr clipped to [median − 3·1.4826·MAD, median + 3·1.4826·MAD] (median/MAD from the training array, applied to Ztr and Zte alike), with a small-MAD guard.

Scores: scorer mean 0.8817 vs best 0.8944 (−0.0127, SE 0.0039; 12 children better / 36 worse). Per set: rqa −0.058, tsfresh −0.010, autocorr −0.005, spectr +0.006, mix +0.004 — the two positives are within seed noise, the rqa loss is large and consistent with my local 3-seed check (0.582 vs 0.638).

Most likely reason: the features are standardized by mean/sd, so heavy-tailed columns have medians far from 0 and small MADs. Median-centered 3·MAD bounds then crush many columns to near-constants (diagnostic: 12 of 27 rqa columns got an upper bound below 1, 8 columns total width under 2), destroying the dynamic range that Manhattan distances need — the opposite of the idea's intent. The fixed ±3 clip around the standardized mean preserves that range better. (Guess: the asymmetric median-centered bounds are the harmful part; a symmetric MAD-width clip might behave differently, but I did not test it.) Conclusion: idea clearly worse, not adopted.
