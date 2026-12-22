# Group-balanced spectral eigenvector scaling

After computing the co-association matrix C and extracting the top 7 eigenvectors U (via top_vectors on row-normalized C), scale each eigenvector column before k-means: for each column u_j of U, divide by the standard deviation of u_j across training rows, then multiply by the inverse of the group-size imbalance factor. Specifically, compute group sizes n_1,...,n_7 from gtr, set w_g = mean(n) / n_g for each group, and scale each training row's embedding vector by w_{gtr[i]} before k-means. Use the rescaled embedding for both group assignment and test placement (test rows get embedded via their C similarities to the rescaled training embedding).

Why: Spectral embedding eigenvectors can under-represent small groups; scaling by inverse group size before the final k-means prevents large groups from absorbing small groups' eigenvector space, improving recall on rare tasks like crawling.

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

## run_python test the group-balanced spectral scaling idea on one set, one seed

```python
import time
import numpy as np
from movement_lab import (train_map, dist, links, top_vectors, unit_rows,
                          kmeans, GROUPS, score)


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    # co-association between training rows and test->train, as in vote_links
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
    Us = U / np.maximum(U.std(0), 1e-12)              # column scaling
    lab1, _ = kmeans(Us, GROUPS, seed)
    n = np.bincount(lab1, minlength=GROUPS).astype(float)
    wgt = n.mean() / np.maximum(n, 1)                 # inverse group-size imbalance
    Us = Us * wgt[lab1][:, None]
    lab, centres = kmeans(Us, GROUPS, seed)
    Tn = T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d
    V = Tn @ Us                                       # test rows in the rescaled space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


t0 = time.time()
r = score(cluster, sets=("autocorr",), seeds=(1,))
print("time", round(time.time() - t0, 1), "s")
print(r)

```

```
script: scripts/step01.py
exit code: 0   time: 9.9 s
--- stdout ---
time 9.8 s
{'autocorr': 0.875, 'mean': 0.875}

```

## run_python baseline best method on autocorr, seed 1

```python
import numpy as np
from movement_lab import score, vote_links

best = lambda Ztr, Zte, seed: vote_links(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3), seed,
                                         maps=30, size=8, passes=100)
print("best  :", score(best, sets=("autocorr",), seeds=(1,)))

```

```
script: scripts/step02.py
exit code: 0   time: 9.55 s
--- stdout ---
best  : {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}

```

## run_python compare column-scaling-only vs full group-balanced scaling on 3 seeds of autocorr

```python
import numpy as np
from movement_lab import (train_map, dist, links, top_vectors, kmeans, GROUPS, score)


def make(maps=30, size=8, passes=100):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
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
        Tn = T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d
        if mode == "colscale":                      # only column scaling, one k-means
            Us = U / np.maximum(U.std(0), 1e-12)
            lab, centres = kmeans(Us, GROUPS, seed)
            V = Tn @ Us
        elif mode == "full":                        # column scaling + group-size weighting
            Us = U / np.maximum(U.std(0), 1e-12)
            lab1, _ = kmeans(Us, GROUPS, seed)
            n = np.bincount(lab1, minlength=GROUPS).astype(float)
            wgt = n.mean() / np.maximum(n, 1)
            Us = Us * wgt[lab1][:, None]
            lab, centres = kmeans(Us, GROUPS, seed)
            V = Tn @ Us
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster


for mode in ("colscale", "full"):
    r = score(make(), sets=("autocorr",), seeds=(1, 2, 3))
    print(mode, round(r["autocorr"], 4))

```

```
script: scripts/step03.py
exit code: 0   time: 52.08 s
--- stdout ---
colscale 0.8866
full 0.875

```

## run_python baseline best on autocorr seeds 1-3 for comparison

```python
import numpy as np
from movement_lab import score, vote_links

best = lambda Ztr, Zte, seed: vote_links(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3), seed,
                                         maps=30, size=8, passes=100)
r = score(best, sets=("autocorr",), seeds=(1, 2, 3))
print("best autocorr seeds 1-3:", round(r["autocorr"], 4))

```

```
script: scripts/step04.py
exit code: 0   time: 26.34 s
--- stdout ---
best autocorr seeds 1-3: 0.9028

```

## score group-balanced spectral eigenvector scaling: column-scaled eigenvectors + row scaling by inverse group size, two k-means passes

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    Us = U / np.maximum(U.std(0), 1e-12)          # column scaling
    lab1, _ = kmeans(Us, GROUPS, seed)
    n = np.bincount(lab1, minlength=GROUPS).astype(float)
    wgt = n.mean() / np.maximum(n, 1)             # inverse group-size imbalance
    Us = Us * wgt[lab1][:, None]
    lab, centres = kmeans(Us, GROUPS, seed)
    Tn = T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d
    V = Tn @ Us                                   # test rows in the rescaled space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8616, best so far 0.8944 on the same seeds: -0.0329 (standard error 0.0040; children better / worse: 5 / 44)
  rqa       0.5660  (-0.0718)
  autocorr  0.8646  (-0.0417)
  spectr    0.9676  (-0.0139)
  mix       0.9560  (-0.0220)
  tsfresh   0.9537  (-0.0150)
time 23.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the group-balanced spectral eigenvector scaling: same 30-map co-association as the best vote_links method, but eigenvector columns divided by their sd, a first k-means pass to get groups, then each training row's embedding stretched by w_g = mean(n)/n_g (inverse group-size imbalance) and a second k-means pass; test rows embedded as the similarity-weighted average of the rescaled training embeddings. Locally on autocorr (3 seeds) it scored 0.875 vs 0.903 for the baseline, and the column-scaling-only variant was also worse (0.887). The full scorer confirms: mean 0.8616 vs best 0.8944 (−0.033), worse on all five sets (rqa −0.072, autocorr −0.042, spectr −0.014, mix −0.022, tsfresh −0.015). Most likely reason: the row-wise w_g stretching distorts the spectral geometry — small groups' embeddings are inflated so k-means centres and nearest-centre test placement become biased toward the stretched (rare-task) regions, and the column sd-scaling plus dropping the unit-row normalization changes the embedding in ways the k-means/test-propagation of vote_links was not built for. The idea fails; the current best stands.
