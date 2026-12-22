# Link-based local group repair

After vote_links returns training groups, compute the ensemble's average link similarity C over training rows. For each row, compare its current group's mean similarity to other members with the best alternative group's mean similarity; move it only when the alternative exceeds the current score by 0.05 and the alternative contains at least three rows. Repeat once, preserving at most seven groups, and place test rows by their unchanged vote_links assignments.

Why: A small number of inconsistent training assignments can distort group naming and the similarity used for reading. Conservative local repair targets those rows while retaining the ensemble's overall structure.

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

## run_python build ensemble similarity S and inspect its scale and timing

```python
import numpy as np
import time
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, score

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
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
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return S, lab, gte

t0 = time.time()
X, y, child = load("autocorr")
# emulate one fold
from movement_lab import folds
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
S, lab, gte = ensemble(Ztr, Zte, 1)
print("time", time.time() - t0)
print("S stats: min %.4f mean %.4f max %.4f" % (S.min(), S.mean(), S.max()))
diag = np.diag(S)
print("diag mean %.4f, offdiag mean %.4f" % (diag.mean(), (S.sum()-diag.sum())/(len(S)**2-len(S))))
print("group sizes", np.bincount(lab, minlength=7))
```

```
script: scripts/step01.py
exit code: 0   time: 2.13 s
--- stdout ---
time 2.0545666217803955
S stats: min 0.0000 mean 0.0189 max 0.6061
diag mean 0.5162, offdiag mean 0.0176
group sizes [48 47 38 67 48 80 56]

```

## run_python test the local repair on autocorr seed 1 fold 0: how many rows move, accuracy change

```python
import numpy as np
import time
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, hits

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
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
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return S, lab, gte

def repair(S, lab, thr=0.05, minsize=3):
    n = len(lab)
    G = int(lab.max()) + 1
    cnt = np.bincount(lab, minlength=G).astype(float)
    new = lab.copy()
    moved = 0
    for i in range(n):
        cur = lab[i]
        # mean similarity to each group, excluding self
        sums = S[i].copy()
        sums[cur] -= S[i, i]
        means = np.zeros(G)
        for g in range(G):
            m = lab == g
            means[g] = sums[m].sum() / max(m.sum() - (1 if g == cur else 0), 1)
        cur_mean = means[cur]
        cand = [g for g in range(G) if g != cur and cnt[g] >= minsize]
        if not cand: continue
        best = max(cand, key=lambda g: means[g])
        if means[best] - cur_mean > thr:
            new[i] = best
            moved += 1
    return new, moved

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
S, lab, gte = ensemble(Ztr, Zte, 1)
print("before:", hits(lab, gte, y[tr], y[te]).mean())
new, moved = repair(S, lab)
print("moved rows:", moved, "of", len(lab))
print("after :", hits(new, gte, y[tr], y[te]).mean())
print("groups after", np.bincount(new, minlength=7))
```

```
script: scripts/step02.py
exit code: 0   time: 2.06 s
--- stdout ---
before: 0.9375
moved rows: 0 of 384
after : 0.9375
groups after [48 47 38 67 48 80 56]

```

## run_python measure the distribution of the repair gain across folds to see if 0.05 ever fires

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, hits

def ensemble(S_out, Ztr, Zte, seed, maps=30, size=8, passes=100):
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
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    S_out.append(S); return lab, gte

X, y, child = load("autocorr")
Ss = []
for f in range(3):
    te = folds(child, 1, 9)[f]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    S = []; lab, gte = ensemble(S, Ztr, Zte, 1)
    S = S[0]
    n = len(lab); G = 7
    cnt = np.bincount(lab, minlength=G).astype(float)
    sums = S.copy()
    sums[np.arange(n), lab] -= np.diag(S)
    means = np.stack([sums[:, lab == g].sum(1) / np.maximum(cnt[g] - (lab == g), 1) for g in range(G)], 1)
    cur = means[np.arange(n), lab]
    other = means.copy(); other[np.arange(n), lab] = -np.inf
    gain = other.max(1) - cur
    print("fold", f, "gain quantiles:", np.round(np.quantile(gain, [0.5, 0.9, 0.95, 0.99, 1.0]), 3),
          "rows>0.05:", int((gain > 0.05).sum()), "rows>0.01:", int((gain > 0.01).sum()),
          "cur mean scale:", np.round(np.quantile(cur, [0.1, 0.5, 0.9]), 3))
```

```
script: scripts/step03.py
exit code: 0   time: 5.83 s
--- stdout ---
fold 0 gain quantiles: [-0.108 -0.048 -0.03  -0.004  0.009] rows>0.05: 0 rows>0.01: 0 cur mean scale: [0.061 0.11  0.213]
fold 1 gain quantiles: [-0.112 -0.054 -0.027 -0.009 -0.003] rows>0.05: 0 rows>0.01: 0 cur mean scale: [0.073 0.113 0.222]
fold 2 gain quantiles: [-0.108 -0.044 -0.022 -0.004  0.025] rows>0.05: 0 rows>0.01: 3 cur mean scale: [0.061 0.111 0.217]

```

## run_python diagnostic: does the repair direction help at lower thresholds on 5 autocorr folds

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, hits

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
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
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return S, lab, gte

def repair(S, lab, thr, minsize=3):
    n = len(lab); G = 7
    cnt = np.bincount(lab, minlength=G).astype(float)
    sums = S.copy()
    sums[np.arange(n), lab] -= np.diag(S)
    means = np.stack([sums[:, lab == g].sum(1) / np.maximum(cnt[g] - (lab == g), 1) for g in range(G)], 1)
    cur = means[np.arange(n), lab]
    other = means.copy(); other[np.arange(n), lab] = -np.inf
    best = other.argmax(1)
    move = (means[np.arange(n), best] - cur > thr) & (cnt[best] >= minsize)
    new = lab.copy(); new[move] = best[move]
    return new, int(move.sum())

X, y, child = load("autocorr")
for thr in (0.05, 0.01, 0.0, -0.05):
    b = a = 0; mv = 0; tot = 0
    for f in range(5):
        te = folds(child, 1, 9)[f]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        S, lab, gte = ensemble(Ztr, Zte, 1)
        new, moved = repair(S, lab, thr)
        b += hits(lab, gte, y[tr], y[te]).sum(); a += hits(new, gte, y[tr], y[te]).sum()
        mv += moved; tot += len(lab)
    print("thr %.2f: moved %d/%d, acc %.4f -> %.4f" % (thr, mv, tot, b/tot, a/tot))
```

```
script: scripts/step04.py
exit code: 0   time: 38.1 s
--- stdout ---
thr 0.05: moved 0/1920, acc 0.1172 -> 0.1172
thr 0.01: moved 4/1920, acc 0.1172 -> 0.1172
thr 0.00: moved 10/1920, acc 0.1172 -> 0.1172
thr -0.05: moved 180/1920, acc 0.1172 -> 0.1172

```

## run_python debug discrepancy between reimplementation and vote_links

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, hits, vote_links

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

# reference: actual vote_links
gtr, gte = vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
print("vote_links acc:", hits(gtr, gte, y[tr], y[te]).mean())

# my reimplementation
S = np.zeros((len(Ztr), len(Ztr)))
T = np.zeros((len(Zte), len(Ztr)))
for i in range(30):
    W = train_map(Ztr, 1000 * 1 + i, 8, passes=100)
    a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
    C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    Q = C / d[:, None] / d
    S += Q[np.ix_(a, a)] / 30
    T += Q[np.ix_(b, a)] / 30
w, U, dd = top_vectors(S, GROUPS)
lab, centres = kmeans(unit_rows(U), GROUPS, 1)
V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
gte2 = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
print("mine acc:", hits(lab, gte2, y[tr], y[te]).mean())
print("same lab:", np.array_equal(lab, gtr), "same gte:", np.array_equal(gte2, gte))
```

```
script: scripts/step05.py
exit code: 0   time: 4.03 s
--- stdout ---
vote_links acc: 0.9375
mine acc: 0.9375
same lab: True same gte: True

```

## run_python rerun repair diagnostic per fold to find the earlier discrepancy

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, hits

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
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
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return S, lab, gte

def repair(S, lab, thr, minsize=3):
    n = len(lab); G = 7
    cnt = np.bincount(lab, minlength=G).astype(float)
    sums = S.copy()
    sums[np.arange(n), lab] -= np.diag(S)
    means = np.stack([sums[:, lab == g].sum(1) / np.maximum(cnt[g] - (lab == g), 1) for g in range(G)], 1)
    cur = means[np.arange(n), lab]
    other = means.copy(); other[np.arange(n), lab] = -np.inf
    best = other.argmax(1)
    move = (means[np.arange(n), best] - cur > thr) & (cnt[best] >= minsize)
    new = lab.copy(); new[move] = best[move]
    return new, int(move.sum())

X, y, child = load("autocorr")
for thr in (0.05, 0.0, -0.05):
    b = a = 0; mv = 0; tot = 0
    for f in range(5):
        te = folds(child, 1, 9)[f]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        S, lab, gte = ensemble(Ztr, Zte, 1)
        new, moved = repair(S, lab, thr)
        hb = hits(lab, gte, y[tr], y[te]); ha = hits(new, gte, y[tr], y[te])
        print("  thr %.2f fold %d: acc %.3f -> %.3f moved %d" % (thr, f, hb.mean(), ha.mean(), moved))
        b += hb.sum(); a += ha.sum(); mv += moved; tot += len(lab)
    print("thr %.2f TOTAL: moved %d/%d, acc %.4f -> %.4f" % (thr, mv, tot, b/tot, a/tot))
```

```
script: scripts/step06.py
exit code: 0   time: 32.21 s
--- stdout ---
  thr 0.05 fold 0: acc 0.938 -> 0.938 moved 0
  thr 0.05 fold 1: acc 0.938 -> 0.938 moved 0
  thr 0.05 fold 2: acc 0.958 -> 0.958 moved 0
  thr 0.05 fold 3: acc 0.979 -> 0.979 moved 0
  thr 0.05 fold 4: acc 0.875 -> 0.875 moved 0
thr 0.05 TOTAL: moved 0/1920, acc 0.1172 -> 0.1172
  thr 0.00 fold 0: acc 0.938 -> 0.938 moved 2
  thr 0.00 fold 1: acc 0.938 -> 0.938 moved 0
  thr 0.00 fold 2: acc 0.958 -> 0.958 moved 4
  thr 0.00 fold 3: acc 0.979 -> 0.979 moved 3
  thr 0.00 fold 4: acc 0.875 -> 0.875 moved 1
thr 0.00 TOTAL: moved 10/1920, acc 0.1172 -> 0.1172
  thr -0.05 fold 0: acc 0.938 -> 0.938 moved 41
  thr -0.05 fold 1: acc 0.938 -> 0.938 moved 34
  thr -0.05 fold 2: acc 0.958 -> 0.958 moved 40
  thr -0.05 fold 3: acc 0.979 -> 0.979 moved 37
  thr -0.05 fold 4: acc 0.875 -> 0.875 moved 28
thr -0.05 TOTAL: moved 180/1920, acc 0.1172 -> 0.1172

```

## run_python minimal check of hits.sum and accumulation arithmetic

```python
import numpy as np
from movement_lab import load, standardize, folds, hits

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
lab = np.zeros(len(tr), int)
lab[:50] = 1
gte = np.zeros(len(te), int)
hb = hits(lab, gte, y[tr], y[te])
print(type(hb), hb.shape, hb.sum(), hb.mean())
b = 0
b += hb.sum()
print("b =", b, type(b))
tot = len(lab)
print("b/tot =", b / tot)
```

```
script: scripts/step07.py
exit code: 0   time: 0.12 s
--- stdout ---
<class 'numpy.ndarray'> (48,) 12 0.25
b = 12 <class 'numpy.int64'>
b/tot = 0.03125

```

## score vote_links ensemble + conservative link-similarity repair of training groups (thr 0.05, minsize 3, one pass); test rows unchanged

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def _ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """Same voting as vote_links, but also returns the ensemble similarity S."""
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
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return S, lab, gte


def _repair(S, lab, thr=0.05, minsize=3):
    """One conservative pass: move a row only if the best other group's mean similarity
    exceeds its current group's by more than thr and that group has >= minsize rows."""
    n, G = len(lab), GROUPS
    cnt = np.bincount(lab, minlength=G).astype(float)
    sums = S.copy()
    sums[np.arange(n), lab] -= np.diag(S)          # exclude self-similarity
    means = np.stack([sums[:, lab == g].sum(1) / np.maximum(cnt[g] - (lab == g), 1)
                      for g in range(G)], 1)
    cur = means[np.arange(n), lab]
    other = means.copy()
    other[np.arange(n), lab] = -np.inf
    best = other.argmax(1)
    move = (means[np.arange(n), best] - cur > thr) & (cnt[best] >= minsize)
    new = lab.copy()
    new[move] = best[move]
    return new


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, lab, gte = _ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100)
    lab = _repair(S, lab)
    return lab, gte
```

```
mean 0.8944, best so far 0.8944 on the same seeds: +0.0000 (standard error 0.0000; children better / worse: 0 / 0)
  rqa       0.6377  (+0.0000)
  autocorr  0.9062  (+0.0000)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9688  (+0.0000)
time 25.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the vote_links ensemble (30 short robust maps, size 8, 100 passes) with its average training-row similarity matrix S returned, followed by one conservative repair pass — a training row moves to another group only if that group's mean S-similarity exceeds its current group's by more than 0.05 and the group has ≥3 rows; test rows keep the unchanged ensemble assignment.

Scores: mean 0.8944, identical to the current best on every feature set, 0 children better / 0 worse — because the repair is a no-op. Diagnostics on autocorr (5 folds, 1920 rows): 0 rows moved at thr 0.05; even thr 0.0 (10 rows) and thr −0.05 (180 rows) changed accuracy on no fold.

Reason (tested): the spectral k-means reading of the normalized ensemble similarity is already locally coherent — for nearly every row the current group has the highest mean similarity, with median gain ≈ −0.11 — so no inconsistent training assignments exist for the repair to fix. The idea's premise (a small number of distorted rows) does not hold for this ensemble.
