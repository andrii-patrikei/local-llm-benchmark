# Degree-normalize C then boost top-k

After averaging the co-association matrices into C, apply the row-degree normalization (C_ij / sqrt(s_i*s_j)) that gained +0.0023/+0.0010. Then, for each row, keep only the top 20 highest values (set rest to zero) before feeding into top_vectors and spectral reading. The two changes are additive: degree normalization equalizes hub influence, then top-k sparsification sharpens boundaries by removing weak cross-group links.

Why: Degree normalization helped by balancing hub rows; top-k sparsification (previously failed at k=35 without normalization) may work after normalization has equalized row scales, making the threshold meaningful.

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

## run_python Time and compare baseline vs degree-norm + top-k variant on autocorr seed 1

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, hits, vote_links

def run(method, s="autocorr", seed=1):
    X, y, child = load(s)
    te = folds(child, seed, 9)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    t0 = time.time()
    gtr, gte = method(Ztr, Zte, seed)
    dt = time.time() - t0
    acc = hits(gtr, gte, y[tr], y[te]).mean()
    return acc, dt, len(set(gtr) | set(gte))

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def variant(Ztr, Zte, seed, k=20, test_proj="sqrt"):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # 1) degree normalization
    s = np.maximum(S.sum(1), 1e-12)
    Sn = S / np.sqrt(s[:, None] * s)
    # 2) top-k per row
    kk = min(k, Sn.shape[1])
    idx = np.argpartition(Sn, -kk, axis=1)[:, -kk:]
    mask = np.zeros_like(Sn, dtype=bool)
    mask[np.arange(len(Sn))[:, None], idx] = True
    Sn = Sn * mask
    w, U, d = top_vectors(Sn, GROUPS)   # d = sqrt(row sums of Sn)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    Tn = T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None]
    V = unit_rows(Tn / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

acc_b, t_b, g_b = run(best)
print(f"baseline: acc={acc_b:.4f} time={t_b:.1f}s groups={g_b}")
for k in (15, 20, 30):
    acc_v, t_v, g_v = run(lambda A, B, s: variant(A, B, s, k=k))
    print(f"variant k={k}: acc={acc_v:.4f} time={t_v:.1f}s groups={g_v}")

```

```
script: scripts/step01.py
exit code: 0   time: 7.88 s
--- stdout ---
baseline: acc=0.9375 time=2.0s groups=7
variant k=15: acc=0.9375 time=1.9s groups=7
variant k=20: acc=0.9375 time=1.9s groups=7
variant k=30: acc=0.9375 time=2.0s groups=7

```

## run_python Ablation: degree-norm only vs +top-k at several k, on autocorr/mix seeds 1-2

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, hits, vote_links

def build(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T

def read(S, T, seed, k=None):
    if k is not None:
        s = np.maximum(S.sum(1), 1e-12)
        S = S / np.sqrt(s[:, None] * s)
        kk = min(k, S.shape[1])
        idx = np.argpartition(S, -kk, axis=1)[:, -kk:]
        mask = np.zeros_like(S, dtype=bool)
        mask[np.arange(len(S))[:, None], idx] = True
        S = S * mask
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    Tn = T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None]
    V = unit_rows(Tn / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

for sname in ("autocorr", "mix"):
    X, y, child = load(sname)
    for seed in (1, 2):
        for fi, te in enumerate(folds(child, seed, 9)[:3]):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
            S, T = build(Ztr, Zte, seed)
            res = {}
            res["base"] = hits(*read(S, T, seed), y[tr], y[te]).mean()
            res["dn"] = hits(*read(S, T, seed, k=10**9), y[tr], y[te]).mean()  # degree-norm only
            for k in (15, 20, 30, 50):
                res[f"k{k}"] = hits(*read(S, T, seed, k=k), y[tr], y[te]).mean()
            print(sname, seed, fi, {a: round(b, 3) for a, b in res.items()})

```

```
script: scripts/step02.py
exit code: 0   time: 24.69 s
--- stdout ---
autocorr 1 0 {'base': np.float64(0.938), 'dn': np.float64(0.938), 'k15': np.float64(0.938), 'k20': np.float64(0.938), 'k30': np.float64(0.938), 'k50': np.float64(0.938)}
autocorr 1 1 {'base': np.float64(0.938), 'dn': np.float64(0.938), 'k15': np.float64(0.938), 'k20': np.float64(0.938), 'k30': np.float64(0.938), 'k50': np.float64(0.938)}
autocorr 1 2 {'base': np.float64(0.958), 'dn': np.float64(0.958), 'k15': np.float64(0.917), 'k20': np.float64(0.958), 'k30': np.float64(0.958), 'k50': np.float64(0.958)}
autocorr 2 0 {'base': np.float64(0.979), 'dn': np.float64(0.979), 'k15': np.float64(0.979), 'k20': np.float64(0.979), 'k30': np.float64(0.979), 'k50': np.float64(0.979)}
autocorr 2 1 {'base': np.float64(0.812), 'dn': np.float64(0.812), 'k15': np.float64(0.812), 'k20': np.float64(0.812), 'k30': np.float64(0.812), 'k50': np.float64(0.812)}
autocorr 2 2 {'base': np.float64(0.896), 'dn': np.float64(0.917), 'k15': np.float64(0.917), 'k20': np.float64(0.917), 'k30': np.float64(0.917), 'k50': np.float64(0.917)}
mix 1 0 {'base': np.float64(1.0), 'dn': np.float64(1.0), 'k15': np.float64(0.875), 'k20': np.float64(1.0), 'k30': np.float64(1.0), 'k50': np.float64(1.0)}
mix 1 1 {'base': np.float64(0.958), 'dn': np.float64(0.958), 'k15': np.float64(0.812), 'k20': np.float64(0.958), 'k30': np.float64(0.958), 'k50': np.float64(0.958)}
mix 1 2 {'base': np.float64(0.979), 'dn': np.float64(0.979), 'k15': np.float64(0.917), 'k20': np.float64(0.979), 'k30': np.float64(0.979), 'k50': np.float64(0.979)}
mix 2 0 {'base': np.float64(0.979), 'dn': np.float64(0.979), 'k15': np.float64(0.958), 'k20': np.float64(0.979), 'k30': np.float64(0.979), 'k50': np.float64(0.979)}
mix 2 1 {'base': np.float64(0.917), 'dn': np.float64(0.917), 'k15': np.float64(0.833), 'k20': np.float64(0.917), 'k30': np.float64(0.917), 'k50': np.float64(0.917)}
mix 2 2 {'base': np.float64(0.979), 'dn': np.float64(0.979), 'k15': np.float64(0.938), 'k20': np.float64(0.979), 'k30': np.float64(0.979), 'k50': np.float64(0.979)}

```

## run_python Check degree-norm+top20 on weak sets rqa and tsfresh

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, hits

def build(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T

def read(S, T, seed, k=None):
    if k is not None:
        s = np.maximum(S.sum(1), 1e-12)
        S = S / np.sqrt(s[:, None] * s)
        kk = min(k, S.shape[1])
        idx = np.argpartition(S, -kk, axis=1)[:, -kk:]
        mask = np.zeros_like(S, dtype=bool)
        mask[np.arange(len(S))[:, None], idx] = True
        S = S * mask
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    Tn = T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None]
    V = unit_rows(Tn / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).argmin(1)

for sname in ("rqa", "tsfresh"):
    X, y, child = load(sname)
    for seed in (1, 2):
        for fi, te in enumerate(folds(child, seed, 9)[:3]):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
            S, T = build(Ztr, Zte, seed)
            b = hits(*read(S, T, seed), y[tr], y[te]).mean()
            dn = hits(*read(S, T, seed, k=10**9), y[tr], y[te]).mean()
            k20 = hits(*read(S, T, seed, k=20), y[tr], y[te]).mean()
            print(sname, seed, fi, f"base={b:.3f} dn={dn:.3f} k20={k20:.3f}")

```

```
script: scripts/step03.py
exit code: 1   time: 1.81 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_484/scripts/step03.py", line 40, in <module>
    b = hits(*read(S, T, seed), y[tr], y[te]).mean()
        ~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_484/movement_lab.py", line 290, in hits
    if len(set(gtr) | set(gte)) > GROUPS or min(gtr.min(), gte.min()) < 0:
                      ~~~^^^^^
TypeError: cannot use 'numpy.ndarray' as a set element (unhashable type: 'numpy.ndarray')

```

## run_python Check degree-norm+top20 on weak sets rqa and tsfresh (fixed argmin)

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, hits

def build(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T

def read(S, T, seed, k=None):
    if k is not None:
        s = np.maximum(S.sum(1), 1e-12)
        S = S / np.sqrt(s[:, None] * s)
        kk = min(k, S.shape[1])
        idx = np.argpartition(S, -kk, axis=1)[:, -kk:]
        mask = np.zeros_like(S, dtype=bool)
        mask[np.arange(len(S))[:, None], idx] = True
        S = S * mask
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    Tn = T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None]
    V = unit_rows(Tn / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

for sname in ("rqa", "tsfresh"):
    X, y, child = load(sname)
    for seed in (1, 2):
        for fi, te in enumerate(folds(child, seed, 9)[:3]):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
            S, T = build(Ztr, Zte, seed)
            b = hits(*read(S, T, seed), y[tr], y[te]).mean()
            dn = hits(*read(S, T, seed, k=10**9), y[tr], y[te]).mean()
            k20 = hits(*read(S, T, seed, k=20), y[tr], y[te]).mean()
            print(sname, seed, fi, f"base={b:.3f} dn={dn:.3f} k20={k20:.3f}")

```

```
script: scripts/step04.py
exit code: 0   time: 22.72 s
--- stdout ---
rqa 1 0 base=0.646 dn=0.688 k20=0.688
rqa 1 1 base=0.604 dn=0.604 k20=0.646
rqa 1 2 base=0.646 dn=0.646 k20=0.667
rqa 2 0 base=0.708 dn=0.729 k20=0.729
rqa 2 1 base=0.521 dn=0.521 k20=0.562
rqa 2 2 base=0.604 dn=0.583 k20=0.542
tsfresh 1 0 base=1.000 dn=1.000 k20=0.979
tsfresh 1 1 base=0.958 dn=0.958 k20=0.958
tsfresh 1 2 base=0.958 dn=0.958 k20=0.958
tsfresh 2 0 base=0.979 dn=0.979 k20=0.979
tsfresh 2 1 base=0.875 dn=0.875 k20=0.896
tsfresh 2 2 base=0.958 dn=0.958 k20=0.958

```

## score vote_links(30 maps, size 8) + degree-normalized co-association S + top-20 sparsification before spectral reading

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # degree-normalize the averaged co-association matrix (equalise hub rows)
    s = np.maximum(S.sum(1), 1e-12)
    S = S / np.sqrt(s[:, None] * s)
    # keep only the top 20 values per row (sharpen boundaries)
    k = min(20, S.shape[1])
    idx = np.argpartition(S, -k, axis=1)[:, -k:]
    mask = np.zeros_like(S, dtype=bool)
    mask[np.arange(len(S))[:, None], idx] = True
    S = S * mask
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    Tn = T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None]
    V = unit_rows(Tn / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8861, best so far 0.8944 on the same seeds: -0.0083 (standard error 0.0029; children better / worse: 13 / 32)
  rqa       0.6748  (+0.0370)
  autocorr  0.8958  (-0.0104)
  spectr    0.9850  (+0.0035)
  mix       0.9387  (-0.0394)
  tsfresh   0.9363  (-0.0324)
time 29.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: a vote_links variant (30 robust maps, size 8, 100 passes, features clipped to ±3) where the averaged co-association matrix S is first degree-normalized (S_ij / sqrt(s_i*s_j)) and then sparsified to the top 20 values per row, before top_vectors + spectral k-means reading; test rows projected into the same eigen-space as in vote_links.

Scores (5 sets, scorer's seeds): mean 0.8861 vs best 0.8944 → −0.0083 (SE 0.0029; 13 children better, 32 worse). Per set: rqa +0.037, spectr +0.004, but autocorr −0.010, mix −0.039, tsfresh −0.032.

Conclusion: the idea is clearly worse overall, so it is not kept. The top-20 sparsification helps only the weak rqa set (cutting noisy cross-group links) but destroys accuracy on the strong sets: there the dense weak links between segments of the same task carry real information that the spectral embedding uses, and zeroing everything outside the top 20 removes it (guess — not directly tested; my dev-fold ablation showed k=20 neutral there, but the full scorer says otherwise on mix/tsfresh). Degree normalization alone looked neutral-to-positive in the ablation, but per instructions I did not pursue it as a separate idea.
