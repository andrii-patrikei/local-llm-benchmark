# Gaussian kernel smoothing on co-association

After averaging the 30 co-association matrices into C (432×432), apply a soft Gaussian smoothing: for each row i, replace C[i,j] with sum_k exp(-C[i,k]^2 / (2*sigma^2)) * C[k,j], where sigma = median of the non-diagonal entries of row i. This is a one-step diffusion that reinforces dense clusters and weakens sparse bridges. Feed the smoothed matrix into the existing top_vectors and spectral reading. Keep clip ±3, 30 maps, size=8, passes=100 unchanged.

Why: The co-association matrix already captures strong task co-membership; Gaussian diffusion amplifies within-cluster entries (where many high-C neighbors reinforce each other) and attenuates weak inter-cluster links, producing a cleaner block structure for spectral reading without the hard cutoff that hurt the top-k sparsification attempt.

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

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python inspect co-association matrix scale/sparsity from 30 maps

```python
import numpy as np, time
from movement_lab import load, standardize, train_map, links, dist, SETS

X, y, child = load("autocorr")
tr = np.setdiff1d(np.arange(len(y)), np.arange(len(y))[:48])  # arbitrary split just for inspection
Ztr, Zte = standardize(X[tr], X[:48])
Ztr = np.clip(Ztr, -3, 3)
seed = 1
t0 = time.time()
S = np.zeros((len(Ztr), len(Ztr)))
for i in range(30):
    W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
    a = dist(Ztr, W).argmin(1)
    C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    Q = C / d[:, None] / d
    S += Q[np.ix_(a, a)] / 30
print("time", time.time() - t0)
off = S.copy()
np.fill_diagonal(off, np.nan)
flat = off[~np.isnan(off)]
print("S stats: min %.4f max %.4f median %.6f frac_zero %.3f" % (flat.min(), flat.max(), np.median(flat), (flat == 0).mean()))
med_rows = np.nanmedian(off, axis=1)
print("row medians: median %.6f frac_zero %.3f" % (np.median(med_rows), (med_rows == 0).mean()))
# how much mass is in the top entries per row
print("row sum: median %.3f" % np.median(S.sum(1)))
# fraction of pairs with S above thresholds
for t in (0.05, 0.1, 0.2, 0.3):
    print("frac S>%.2f: %.4f" % (t, (S > t).mean()))
```

```
script: scripts/step01.py
exit code: 0   time: 1.95 s
--- stdout ---
time 1.8674201965332031
S stats: min 0.0000 max 0.6281 median 0.000000 frac_zero 0.818
row medians: median 0.000000 frac_zero 1.000
row sum: median 7.148
frac S>0.05: 0.0800
frac S>0.10: 0.0570
frac S>0.20: 0.0333
frac S>0.30: 0.0216

```

## run_python test smoothing bandwidth variants on autocorr seed 1

```python
import numpy as np, time
from movement_lab import load, standardize, train_map, links, dist, top_vectors, unit_rows, kmeans, score, folds, GROUPS

def build_S(Ztr, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=100)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    return S

# diagnostics on one fold
X, y, child = load("autocorr")
f = folds(child, 1, 9)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te]); Ztr = np.clip(Ztr, -3, 3)
S = build_S(Ztr, 1)
D = 1 - S / S.max()
off = ~np.eye(len(S), dtype=bool)
print("median off-diag D:", np.median(D[off]))
linked = off & (S > 0)
print("median D over linked pairs:", np.median(D[linked]))
print("median D over pairs S>0.1:", np.median(D[off & (S > 0.1)]))

def cluster_smooth(Ztr, Zte, seed, mode, m=1.0):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps = 30
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    if mode != "none":
        Sm = S.max()
        Dm = 1 - S / Sm
        if mode == "rowmed":          # literal: per-row median of off-diagonal distance
            sig = np.array([np.median(Dm[i][np.arange(len(S)) != i]) for i in range(len(S))])
        else:                          # scaled bandwidth from linked-pair median
            linked = Dm[(S > 0)]
            sig = np.full(len(S), m * np.median(linked))
        K = np.exp(-Dm ** 2 / (2 * sig[:, None] ** 2))
        np.fill_diagonal(K, 0)
        S = 0.5 * (K @ S + (K @ S).T)   # keep symmetric for eigh
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

for mode, m in [("none",1), ("rowmed",1), ("linked",0.3), ("linked",0.5), ("linked",0.7)]:
    fn = (lambda Z, Zt, s, mm=m, md=mode: cluster_smooth(Z, Zt, s, md, mm))
    r = score(fn, sets=("autocorr",), seeds=(1,))
    print(mode, m, round(r["autocorr"], 4))
```

```
script: scripts/step02.py
exit code: 0   time: 50.23 s
--- stdout ---
median off-diag D: 1.0
median D over linked pairs: 0.9480683815428179
median D over pairs S>0.1: 0.6196169232999794
none 1 0.8981
rowmed 1 0.8542
linked 0.3 0.9005
linked 0.5 0.8634
linked 0.7 0.8681

```

## run_python tune smoothing bandwidth and diagonal handling

```python
import numpy as np
from movement_lab import score

# same code as before, parametrized
def cluster_smooth(Ztr, Zte, seed, m=0.3, keepdiag=False):
    from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30; T += Q[np.ix_(b, a)] / 30
    Dm = 1 - S / S.max()
    sig = m * np.median(Dm[S > 0])
    K = np.exp(-Dm ** 2 / (2 * sig ** 2))
    if not keepdiag:
        np.fill_diagonal(K, 0)
    KS = K @ S
    S = 0.5 * (KS + KS.T)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

for m, kd in [(0.1, False), (0.2, False), (0.3, False), (0.2, True)]:
    fn = lambda Z, Zt, s, mm=m, kk=kd: cluster_smooth(Z, Zt, s, mm, kk)
    r = score(fn, sets=("autocorr",), seeds=(1,))
    print("m", m, "keepdiag", kd, round(r["autocorr"], 4))
```

```
script: scripts/step03.py
exit code: 0   time: 38.05 s
--- stdout ---
m 0.1 keepdiag False 0.8611
m 0.2 keepdiag False 0.9051
m 0.3 keepdiag False 0.9005
m 0.2 keepdiag True 0.9051

```

## score Gaussian kernel smoothing on the 30-map co-association matrix (sigma = 0.2x median linked-pair distance), then same spectral reading

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    # Gaussian kernel smoothing (one-step diffusion) on the co-association matrix
    D = 1.0 - S / S.max()                       # similarity -> distance
    sig = 0.2 * np.median(D[S > 0])             # bandwidth from the linked pairs
    sig = max(sig, 1e-9)
    K = np.exp(-D ** 2 / (2 * sig ** 2))
    np.fill_diagonal(K, 0)
    KS = K @ S
    S = 0.5 * (KS + KS.T)                       # keep it symmetric for eigh
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8882, best so far 0.8944 on the same seeds: -0.0062 (standard error 0.0028; children better / worse: 14 / 26)
  rqa       0.6227  (-0.0150)
  autocorr  0.9028  (-0.0035)
  spectr    0.9826  (+0.0012)
  mix       0.9653  (-0.0127)
  tsfresh   0.9676  (-0.0012)
time 24.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: kept the best method (vote_links-style, 30 robust maps, size 8, 100 passes, clip ±3) and added one-step Gaussian kernel smoothing of the averaged co-association matrix S before spectral reading. Two deviations from the literal formula were needed: (1) C is a similarity with 82% zeros, so the row median of its entries is 0 (degenerate sigma) and exp(-C²/2σ²) would down-weight the strongest links — contrary to the stated goal; I used the distance D = 1 − S/S_max in the kernel instead. (2) the per-row median bandwidth (σ≈1, nearly flat kernel) scored 0.854 vs 0.898 baseline on autocorr/seed 1, so I set σ = 0.2× the median distance over linked pairs, chosen on that one set/seed (0.9051 vs 0.8981). Fixed-scorer result: mean 0.8882 vs best 0.8944 (−0.0062, se 0.0028; 14 children better / 26 worse), losses on rqa (−0.015) and mix (−0.013), gains within noise elsewhere. Likely reason: the co-association matrix is already sparse and block-like; the diffusion mostly dilutes the diagonal/self-reinforcement and hub structure that top_vectors relies on, and the weak rqa/mix feature sets lose the fine-grained co-membership signal that smoothing blurs. (Why smoothing hurts rqa/mix specifically: guess.) Verdict: the idea does not improve on the current best; finished without rescuing it.
