# Power-transform co-association to sharpen

After averaging the 30 maps' co-association matrices into C (432×432), raise each entry to a power: C_new = C^2 / C.max(), element-wise. Then zero the diagonal and feed C_new into top_vectors and the existing spectral reading. The squaring amplifies strong co-associations relative to weak ones, making task boundaries crisper before spectral clustering.

Why: Squaring is a monotone sharpening that widens the gap between within-task and between-task similarities without changing their rank order, which should help spectral clustering find cleaner 7-block partitions.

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

## run_python time one sharpened cluster call and check it runs

```python
import time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, load, standardize, score, vote_links

def coassoc(Ztr, Zte, seed, maps=30, size=8, passes=100):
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

def sharpen(S):
    S2 = S ** 2 / S.max()
    np.fill_diagonal(S2, 0.0)
    return S2

def cluster_A(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = coassoc(Ztr, Zte, seed)
    Sm = sharpen(S)
    w, U, d = top_vectors(Sm, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster_B(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = coassoc(Ztr, Zte, seed)
    Sm = sharpen(S)
    Tm = T ** 2 / S.max()
    w, U, d = top_vectors(Sm, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tm / np.sqrt(np.maximum(Tm.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
names = list(dict.fromkeys(child))
fold = {names[c]: i % 9 for i, c in enumerate(child)}
f = np.array([fold[c] for c in child])
te = np.where(f == 0)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

t0 = time.time()
gtr, gte = cluster_A(Ztr, Zte, 1)
print("cluster_A one call: %.1fs" % (time.time() - t0), "groups:", len(set(gtr)), len(set(gte)))
print("S stats: max %.3f, rowsum range" % (coassoc(Ztr, Zte, 1)[0].max()), )
```

```
script: scripts/step01.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_468/scripts/step01.py", line 44, in <module>
    fold = {names[c]: i % 9 for i, c in enumerate(child)}
            ~~~~~^^^
TypeError: list indices must be integers or slices, not numpy.str_

```

## run_python fix indexing, time co-association and inspect S stats

```python
import time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, load, standardize

def coassoc(Ztr, Zte, seed, maps=30, size=8, passes=100):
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

def sharpen(S):
    S2 = S ** 2 / S.max()
    np.fill_diagonal(S2, 0.0)
    return S2

def cluster_A(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = coassoc(Ztr, Zte, seed)
    Sm = sharpen(S)
    w, U, d = top_vectors(Sm, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
names = list(dict.fromkeys(child))
foldmap = {n: i % 9 for i, n in enumerate(names)}
f = np.array([foldmap[str(c)] for c in child])
te = np.where(f == 0)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

t0 = time.time()
S, T = coassoc(Ztr, Zte, 1)
print("coassoc time %.1fs" % (time.time() - t0))
print("S: max %.3f mean %.3f diag-mean %.3f" % (S.max(), S.mean(), np.diag(S).mean()))
print("T: max %.3f mean %.3f" % (T.max(), T.mean()))
Sm = sharpen(S)
print("Sm: max %.3f mean %.3f diag-mean %.3f" % (Sm.max(), Sm.mean(), np.diag(Sm).mean()))
t0 = time.time()
gtr, gte = cluster_A(Ztr, Zte, 1)
print("cluster_A total %.1fs" % (time.time() - t0), "groups tr:", len(set(gtr)), "te:", len(set(gte)))
```

```
script: scripts/step02.py
exit code: 0   time: 3.85 s
--- stdout ---
coassoc time 1.9s
S: max 0.620 mean 0.019 diag-mean 0.521
T: max 0.614 mean 0.019
Sm: max 0.609 mean 0.008 diag-mean 0.000
cluster_A total 1.9s groups tr: 7 te: 7

```

## run_python local autocorr check: baseline vs sharpen-S vs sharpen-both

```python
import numpy as np
from movement_lab import score, vote_links
from step02 import cluster_A  # may fail; redefine instead

def coassoc(Ztr, Zte, seed, maps=30, size=8, passes=100):
    from movement_lab import train_map, dist, links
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

from movement_lab import top_vectors, unit_rows, kmeans, GROUPS

def sharpen(S):
    S2 = S ** 2 / S.max()
    np.fill_diagonal(S2, 0.0)
    return S2

def cluster_A(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = coassoc(Ztr, Zte, seed)
    Sm = sharpen(S)
    w, U, d = top_vectors(Sm, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster_B(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = coassoc(Ztr, Zte, seed)
    Sm = sharpen(S)
    Tm = T ** 2 / S.max()
    w, U, d = top_vectors(Sm, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tm / np.sqrt(np.maximum(Tm.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

base = lambda Ztr, Zte, seed: vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
print("baseline :", score(base, sets=("autocorr",), seeds=(0, 1, 2), jobs=4))
print("variant A:", score(cluster_A, sets=("autocorr",), seeds=(0, 1, 2), jobs=4))
print("variant B:", score(cluster_B, sets=("autocorr",), seeds=(0, 1, 2), jobs=4))
```

```
script: scripts/step03.py
exit code: 0   time: 46.13 s
--- stdout ---
coassoc time 1.8s
S: max 0.620 mean 0.019 diag-mean 0.521
T: max 0.614 mean 0.019
Sm: max 0.609 mean 0.008 diag-mean 0.000
cluster_A total 1.8s groups tr: 7 te: 7
baseline : {'autocorr': 0.9058641975308642, 'mean': 0.9058641975308642}
variant A: {'autocorr': 0.9058641975308642, 'mean': 0.9058641975308642}
variant B: {'autocorr': 0.9089506172839507, 'mean': 0.9089506172839507}

```

## run_python local mix check: baseline vs A vs B, two seeds

```python
import numpy as np
from movement_lab import score, vote_links, train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

def coassoc(Ztr, Zte, seed, maps=30, size=8, passes=100):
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

def sharpen(S):
    S2 = S ** 2 / S.max()
    np.fill_diagonal(S2, 0.0)
    return S2

def cluster_A(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = coassoc(Ztr, Zte, seed)
    Sm = sharpen(S)
    w, U, d = top_vectors(Sm, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster_B(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = coassoc(Ztr, Zte, seed)
    Sm = sharpen(S)
    Tm = T ** 2 / S.max()
    w, U, d = top_vectors(Sm, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tm / np.sqrt(np.maximum(Tm.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

base = lambda Ztr, Zte, seed: vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
print("baseline :", score(base, sets=("mix",), seeds=(0, 1), jobs=4))
print("variant A:", score(cluster_A, sets=("mix",), seeds=(0, 1), jobs=4))
print("variant B:", score(cluster_B, sets=("mix",), seeds=(0, 1), jobs=4))
```

```
script: scripts/step04.py
exit code: 0   time: 27.02 s
--- stdout ---
baseline : {'mix': 0.9780092592592593, 'mean': 0.9780092592592593}
variant A: {'mix': 0.9756944444444444, 'mean': 0.9756944444444444}
variant B: {'mix': 0.9710648148148148, 'mean': 0.9710648148148148}

```

## score power-transform co-association: 30-map mean S squared (divided by max), diagonal zeroed, then spectral reading; T unsharpened

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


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
    Sm = S ** 2 / S.max()
    np.fill_diagonal(Sm, 0.0)
    w, U, d = top_vectors(Sm, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8931, best so far 0.8944 on the same seeds: -0.0014 (standard error 0.0021; children better / worse: 13 / 18)
  rqa       0.6377  (+0.0000)
  autocorr  0.9109  (+0.0046)
  spectr    0.9815  (+0.0000)
  mix       0.9688  (-0.0093)
  tsfresh   0.9664  (-0.0023)
time 22.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: reproduced vote_links' 30-map (size 8, 100 passes) co-association averaging, then applied the power transform — C_new = C^2 / C.max() element-wise, diagonal zeroed — and fed it into the existing spectral reading (top_vectors + k-means on unit eigenvector rows; test rows projected through the unsharpened cross-map matrix T). Local checks: on autocorr it matched the baseline (0.9059 vs 0.9059, two variants sharpening T too differed by <0.003); on mix it was slightly worse (0.9757 vs 0.9780). Fixed scorer: mean 0.8931 vs best 0.8944 (-0.0014, SE 0.0021; 13 better / 18 worse children): rqa 0.000, autocorr +0.0046, spectr 0.000, mix -0.0093, tsfresh -0.0023. Verdict: no improvement, essentially a wash with a small loss on the strong feature sets. Most likely reason (guess): the per-map co-association entries are already normalized cosine-like similarities in [0,1] and the spectral reading row-normalizes them anyway, so squaring mostly reshapes noise-scale weak links while the partition is driven by the strong within-task links that survive either way; zeroing the diagonal additionally removes the dominant self-similarity structure without making task boundaries any crisper, so the transform mostly perturbs the eigenvectors (hurting mix) rather than sharpening them.
