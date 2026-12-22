# Second-order neighborhood in spectral embedding

After averaging the 30 maps' co-association matrices into C (432×432), compute C2 = C @ C (not C@C as tried before, but C2 = 0.5*C + 0.5*C@C). Row-normalize C2 and feed into the existing spectral reading (top_vectors for 7 eigenvectors, kmeans). The mixing with original C prevents the dominance problem of pure C@C.

Why: Pure C@C amplifies connectivity structure and failed before. Mixing 50/50 with original C adds neighborhood consistency (rows connected through common neighbors become more similar) without fully amplifying the dominant component. This should sharpen task boundaries in weak feature sets where C is noisy.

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

## run_python check the second-order method runs and compare with best on one set/seed

```python
import time, numpy as np
from movement_lab import score, train_map, links, dist, top_vectors, kmeans, unit_rows
from best import cluster as best_cluster

def cluster(Ztr, Zte, seed, mix=0.5):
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
    C2 = (1 - mix) * S + mix * (S @ S)
    C2 = C2 / np.maximum(C2.sum(1, keepdims=True), 1e-12)
    w, U, d = top_vectors(C2, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    Tn = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    V = unit_rows(Tn @ U / w)
    pred = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, pred

t0 = time.time()
r = score(cluster, sets=("autocorr",), seeds=(1,))
print("new:", r, "%.1fs" % (time.time() - t0))
t0 = time.time()
r2 = score(best_cluster, sets=("autocorr",), seeds=(1,))
print("best:", r2, "%.1fs" % (time.time() - t0))
```

```
script: scripts/step01.py
exit code: 0   time: 18.96 s
--- stdout ---
new: {'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778} 9.7s
best: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481} 9.2s

```

## run_python compare mix=0 vs mix=0.5 on the weak rqa set and autocorr, seeds 1-3

```python
import time, numpy as np
from movement_lab import score, train_map, links, dist, top_vectors, kmeans, unit_rows

def cluster(Ztr, Zte, seed, mix=0.5):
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
    C2 = (1 - mix) * S + mix * (S @ S)
    C2 = C2 / np.maximum(C2.sum(1, keepdims=True), 1e-12)
    w, U, d = top_vectors(C2, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    Tn = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    V = unit_rows(Tn @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

for setname in ("rqa", "autocorr"):
    for mix in (0.0, 0.5):
        t0 = time.time()
        f = lambda Z, T, s, m=mix: cluster(Z, T, s, m)
        r = score(f, sets=(setname,), seeds=(1, 2, 3))
        print(setname, "mix=%.1f" % mix, r[setname], "%.0fs" % (time.time() - t0))
```

```
script: scripts/step02.py
exit code: 0   time: 102.46 s
--- stdout ---
rqa mix=0.0 0.6358024691358025 25s
rqa mix=0.5 0.6350308641975309 25s
autocorr mix=0.0 0.9035493827160493 27s
autocorr mix=0.5 0.9050925925925926 26s

```

## score Second-order neighborhood: C2 = 0.5*C + 0.5*C@C, row-normalized, spectral reading

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows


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
    C2 = 0.5 * S + 0.5 * (S @ S)
    C2 = C2 / np.maximum(C2.sum(1, keepdims=True), 1e-12)
    w, U, d = top_vectors(C2, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    Tn = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    V = unit_rows(Tn @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8940, best so far 0.8944 on the same seeds: -0.0005 (standard error 0.0014; children better / worse: 11 / 15)
  rqa       0.6331  (-0.0046)
  autocorr  0.9074  (+0.0012)
  spectr    0.9826  (+0.0012)
  mix       0.9769  (-0.0012)
  tsfresh   0.9699  (+0.0012)
time 32.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the second-order neighborhood idea: average 30 robust maps' co-association matrices into C (432x432), form C2 = 0.5*C + 0.5*C@C, row-normalize, then the existing spectral reading (7 eigenvectors via top_vectors, k-means) with test rows projected through T @ U / w. It runs fast (~30 s for 5 sets x 3 seeds). Score: mean 0.8940 vs best 0.8944, difference -0.0005 with standard error 0.0014 — statistically indistinguishable from the current best, with per-set deltas between -0.005 and +0.001 (worse on the weak rqa set, +0.001 on autocorr/spectr/tsfresh). Local run_python checks confirmed this: mix=0.5 vs mix=0.0 changed rqa by -0.001 and autocorr by +0.002, well inside seed noise. Conclusion: the 50/50 mixing neither rescues nor amplifies the dominant-component problem — the second-order term adds little beyond the already-dense averaged co-association matrix, so the spectral reading extracts essentially the same embedding. Most likely reason (guess): with 30 maps and node-size-8 links, C is already strongly smoothed and near block-diagonal, so C@C mostly rescales existing block structure rather than adding new neighborhood information; the 0.5 weight then changes little relative to plain C. Not worth keeping over the simpler best method.
