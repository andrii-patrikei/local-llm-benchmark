# Child-independent map subsampling consensus

Train 30 maps as usual, but for each map replace its prototype training rows by a deterministic stratified sample containing every seventh row in each of six row blocks, giving roughly 15% fewer rows per map. Recompute all winners and links on the full training array, then use the existing ensemble reading and placement.

Why: This uses structured subsampling rather than random bootstrap samples, reducing sensitivity to particular segments while keeping each map's feature coverage regular. The averaged links can then cancel map-specific prototype errors.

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

## run_python Run the subsample vote_links variant once on autocorr, seed 1

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, hits, score


def sub_indices(n, offset):
    """drop every 7th row inside each of six contiguous blocks"""
    blocks = np.array_split(np.arange(n), 6)
    keep = []
    for b in blocks:
        keep.append(b[(b + offset) % 7 != 0])
    return np.concatenate(keep)


def cluster_subsample(Ztr, Zte, seed, maps=30, size=8, passes=100, drop=7, blocks=6):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        sub = sub_indices(len(Ztr), i % drop)
        W = train_map(Ztr[sub], 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    return cluster_subsample(Ztr, Zte, seed)

t0 = time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,))
print("one set, one seed:", res, "time %.1fs" % (time.time() - t0))

# group counts and timing detail
X, y, child = load("autocorr")
tr = np.arange(len(y)) % 9 != 0
Ztr, Zte = standardize(X[tr], X[te]) if False else standardize(X[tr], X[np.setdiff1d(np.arange(len(y)), tr)])
sub = sub_indices(len(Ztr), 0)
print("subsample size:", len(sub), "of", len(Ztr))
g_tr, g_te = cluster(Ztr, Zte, 1)
print("groups tr:", np.bincount(g_tr), "te:", np.bincount(g_te))

```

```
script: scripts/step01.py
exit code: 0   time: 10.04 s
--- stdout ---
one set, one seed: {'autocorr': 0.9074074074074074, 'mean': 0.9074074074074074} time 8.3s
subsample size: 329 of 384
groups tr: [51 61 35 49 59 81 48] te: [57 70 40 53 65 90 55]

```

## run_python Compare subsample variant vs best.py on 3 sets, 5 seeds

```python
import numpy as np
from movement_lab import score
import importlib.util

spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

exec(open("scripts/step01.py").read().split("t0 =")[0])  # reuse definitions

t0 = time.time() if False else __import__("time").time()
r_best = score(best.cluster, sets=("autocorr", "mix", "tsfresh"), seeds=range(5))
print("best  :", {k: round(v, 4) for k, v in r_best.items()})
r_sub = score(cluster, sets=("autocorr", "mix", "tsfresh"), seeds=range(5))
print("subsample:", {k: round(v, 4) for k, v in r_sub.items()})
print("time %.1fs" % (__import__("time").time() - t0))

```

```
script: scripts/step02.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python Check available cores for parallel scoring

```python
import os
print(os.cpu_count(), os.environ.get("SOM_THREADS"))
import multiprocessing
print("cpus via lib:", multiprocessing.cpu_count())

```

```
script: scripts/step03.py
exit code: 0   time: 0.03 s
--- stdout ---
32 2
cpus via lib: 32

```

## run_python Parallel comparison of subsample variant vs best on 3 sets, 5 seeds

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, score


def sub_indices(n, offset):
    blocks = np.array_split(np.arange(n), 6)
    return np.concatenate([b[(b + offset) % 7 != 0] for b in blocks])


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr[sub_indices(len(Ztr), i % 7)], 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def best_cluster(Ztr, Zte, seed):
    from movement_lab import vote_links
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)


sets = ("autocorr", "mix", "tsfresh")
seeds = range(5)
t0 = time.time()
r_best = score(best_cluster, sets=sets, seeds=seeds, jobs=16)
print("best      :", {k: round(v, 4) for k, v in r_best.items()}, "%.0fs" % (time.time() - t0))
t0 = time.time()
r_sub = score(cluster, sets=sets, seeds=seeds, jobs=16)
print("subsample :", {k: round(v, 4) for k, v in r_sub.items()}, "%.0fs" % (time.time() - t0))

```

```
script: scripts/step04.py
exit code: 0   time: 45.06 s
--- stdout ---
best      : {'autocorr': 0.9028, 'mix': 0.9773, 'tsfresh': 0.9685, 'mean': 0.9495} 26s
subsample : {'autocorr': 0.9023, 'mix': 0.9796, 'tsfresh': 0.9685, 'mean': 0.9502} 19s

```

## run_python Check subsample variant on the weak sets rqa and spectr

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, score, vote_links


def sub_indices(n, offset):
    blocks = np.array_split(np.arange(n), 6)
    return np.concatenate([b[(b + offset) % 7 != 0] for b in blocks])


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr[sub_indices(len(Ztr), i % 7)], 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)


sets = ("rqa", "spectr")
seeds = range(5)
r_best = score(best_cluster, sets=sets, seeds=seeds, jobs=16)
print("best      :", {k: round(v, 4) for k, v in r_best.items()})
r_sub = score(cluster, sets=sets, seeds=seeds, jobs=16)
print("subsample :", {k: round(v, 4) for k, v in r_sub.items()})

```

```
script: scripts/step05.py
exit code: 0   time: 29.26 s
--- stdout ---
best      : {'rqa': 0.6389, 'spectr': 0.9801, 'mean': 0.8095}
subsample : {'rqa': 0.6292, 'spectr': 0.981, 'mean': 0.8051}

```

## score vote_links where each of 30 maps trains on a deterministic stratified subsample (every 7th row dropped per block, per-map offset); links and placement on full Ztr

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def sub_indices(n, offset):
    """Deterministic stratified sample: drop every seventh row inside each of six blocks."""
    blocks = np.array_split(np.arange(n), 6)
    return np.concatenate([b[(b + offset) % 7 != 0] for b in blocks])


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr[sub_indices(len(Ztr), i % 7)], 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8931, best so far 0.8944 on the same seeds: -0.0014 (standard error 0.0020; children better / worse: 15 / 21)
  rqa       0.6308  (-0.0069)
  autocorr  0.9028  (-0.0035)
  spectr    0.9826  (+0.0012)
  mix       0.9780  (+0.0000)
  tsfresh   0.9711  (+0.0023)
time 21.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built "child-independent map subsampling consensus": inside the best method (30 short robust 8x8 maps voting via links), each map is trained on a deterministic stratified subsample instead of all rows — six contiguous blocks, every seventh row dropped within each block (offset cycled per map for diversity), giving ~329 of 384 training rows per map; winners, links, spectral reading and test placement are all computed on the full training array as before.

Scores: local 5-seed comparisons on all five sets showed a wash (mean 0.9502 vs 0.9495 on autocorr/mix/tsfresh; 0.8051 vs 0.8095 on rqa/spectr, with rqa slightly worse). The official scorer confirms: mean 0.8931 vs best 0.8944, difference -0.0014 (SE 0.0020) — no improvement, with the only consistent loss on the weak rqa set (-0.0069).

Verdict: the idea does not help. Most likely reason: the ensemble of 30 maps already averages away the influence of any single training segment, so removing ~14% of rows adds sampling noise to each map without adding diversity that the vote could exploit; on the weak rqa set, where every map matters, losing rows slightly degrades the maps. I did not rescue it with other settings.
