# Trimmed-mean ensemble co-association

After averaging the 30 individual co-association matrices into C (432×432), replace each entry C[i,j] with the trimmed mean across the 30 per-map matrices, computed as: sort the 30 values for each (i,j) pair, drop the bottom 5 and top 5, and average the remaining 20. Feed this trimmed-mean matrix into top_vectors and the existing spectral reading. Keep everything else (clip ±3, size=8, passes=100, 30 maps) unchanged.

Why: With 30 maps, roughly 17% of each map's co-association entries can be noisy outliers from unlucky initialization or under-trained nodes. A trimmed mean is a robust alternative to the plain average that suppresses per-map noise without discarding entire maps (which hurt when ensemble size was reduced) or per-entry rank normalization (which destroyed magnitude information).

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

## run_python time current best vs trimmed-mean ensemble on one autocorr fold

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, vote_links, score

X, y, child = load("autocorr")
f = folds(child, 1, 9)
te = np.concatenate(f[0])
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

# current best, one fold
t0 = time.time()
gtr, gte = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
print("best  time %.1fs groups tr %d te %d" % (time.time()-t0, len(set(gtr.tolist())), len(set(gte.tolist()))))

def trimmed(Ztr, Zte, seed, maps=30, size=8, passes=100, trim=5):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    T = np.zeros((len(Zte), len(Ztr)))
    Ms = np.empty((maps, len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Ms[i] = Q[np.ix_(a, a)]
        T += Q[np.ix_(b, a)] / maps
    Ss = np.sort(Ms, axis=0)
    S = Ss[trim:-trim].mean(0)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
gtr2, gte2 = trimmed(Ztr, Zte, 1)
print("trimmed time %.1fs groups tr %d te %d" % (time.time()-t0, len(set(gtr2.tolist())), len(set(gte2.tolist()))))

# quick accuracy on this fold for both (using labels just for the local check)
from movement_lab import hits
print("best acc %.3f trimmed acc %.3f" % (hits(gtr,gte,y[tr],y[te])[0].mean(), hits(gtr2,gte2,y[tr],y[te])[0].mean()))

```

```
script: scripts/step01.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_488/scripts/step01.py", line 7, in <module>
    te = np.concatenate(f[0])
ValueError: zero-dimensional arrays cannot be concatenated

```

## run_python time current best vs trimmed-mean ensemble on one autocorr fold

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, vote_links, hits

X, y, child = load("autocorr")
f = folds(child, 1, 9)
te = f[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

t0 = time.time()
gtr, gte = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
print("best  time %.1fs groups tr %d te %d" % (time.time()-t0, len(set(gtr.tolist())), len(set(gte.tolist()))))

def trimmed(Ztr, Zte, seed, maps=30, size=8, passes=100, trim=5):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    T = np.zeros((len(Zte), len(Ztr)))
    Ms = np.empty((maps, len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Ms[i] = Q[np.ix_(a, a)]
        T += Q[np.ix_(b, a)] / maps
    Ss = np.sort(Ms, axis=0)
    S = Ss[trim:-trim].mean(0)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
gtr2, gte2 = trimmed(Ztr, Zte, 1)
print("trimmed time %.1fs groups tr %d te %d" % (time.time()-t0, len(set(gtr2.tolist())), len(set(gte2.tolist()))))
print("best acc %.3f trimmed acc %.3f" % (hits(gtr,gte,y[tr],y[te])[0].mean(), hits(gtr2,gte2,y[tr],y[te])[0].mean()))

```

```
script: scripts/step02.py
exit code: 0   time: 3.92 s
--- stdout ---
best  time 2.0s groups tr 7 te 7
trimmed time 1.9s groups tr 7 te 7
best acc 0.000 trimmed acc 0.000

```

## run_python check accuracy on one fold for best vs trimmed

```python
import numpy as np
from movement_lab import load, standardize, folds, hits
exec(open("scripts/step02.py").read().split("t0 = time.time()")[0])  # reuse setup
# just rerun the two methods quickly with proper accuracy
from movement_lab import vote_links

X, y, child = load("autocorr")
f = folds(child, 1, 9)
te = f[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
gtr, gte = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
print("best acc %.3f" % hits(gtr,gte,y[tr],y[te]).mean())

def trimmed(Ztr, Zte, seed, maps=30, size=8, passes=100, trim=5):
    from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    T = np.zeros((len(Zte), len(Ztr)))
    Ms = np.empty((maps, len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Ms[i] = Q[np.ix_(a, a)]
        T += Q[np.ix_(b, a)] / maps
    Ss = np.sort(Ms, axis=0)
    S = Ss[trim:-trim].mean(0)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
gtr2, gte2 = trimmed(Ztr, Zte, 1)
print("trimmed acc %.3f" % hits(gtr2,gte2,y[tr],y[te]).mean())

```

```
script: scripts/step03.py
exit code: 0   time: 3.84 s
--- stdout ---
best acc 0.938
trimmed acc 0.938

```

## score trimmed-mean (drop 5 lowest/5 highest) across 30 per-map co-association matrices, rest of vote_links unchanged

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes, trim = 30, 8, 100, 5
    T = np.zeros((len(Zte), len(Ztr)))
    Ms = np.empty((maps, len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Ms[i] = Q[np.ix_(a, a)]
        T += Q[np.ix_(b, a)] / maps
    S = np.sort(Ms, axis=0)[trim:-trim].mean(0)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8942, best so far 0.8944 on the same seeds: -0.0002 (standard error 0.0024; children better / worse: 17 / 22)
  rqa       0.6308  (-0.0069)
  autocorr  0.9109  (+0.0046)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9699  (+0.0012)
time 23.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the trimmed-mean ensemble co-association: 30 robust 8x8 maps (passes=100, clip ±3) each produce a normalized co-association matrix over training rows; for every pair the 30 values are sorted, the 5 lowest and 5 highest dropped, and the remaining 20 averaged. This matrix replaces the plain mean in top_vectors + spectral reading; test projection T stays the plain average. Scored 0.8942 mean vs the current best 0.8944 on the same seeds (-0.0002, SE 0.0024): rqa -0.0069, autocorr +0.0046, spectr/mix 0.0000, tsfresh +0.0012. The idea is a wash — trimming 17% of each map's noisy entries neither sharpens nor blurs the co-association enough to matter; the plain average of 30 maps already suppresses per-map noise by itself, so removing outliers adds no information. Likely reason (guess): the per-map noise is mostly symmetric and cancels in the mean, so the trimmed mean mainly discards real signal in the tails of the distribution rather than noise.
