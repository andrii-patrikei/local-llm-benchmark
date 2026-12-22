# Read links with PAM medoids

Build the same 30-map ensemble and average its training-row co-association matrix, but replace the final spectral k-means reading with pam(1-C, k=7). Use the resulting group medoids and spectral embedding to place test rows without changing map training or feature preprocessing.

Why: Medoids represent dense link communities rather than allowing k-means centres to be pulled by a few poorly connected rows. This targets the reading step, where earlier experiments already found the largest gains.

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

## run_python check runtime, group count of the PAM-reading ensemble method

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, pam, GROUPS, score, vote_links

def cluster(Ztr, Zte, seed, place="rep"):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    lab = pam(1.0 - S, GROUPS)
    if place == "rep":
        reps = np.zeros(GROUPS, int)
        for g in range(GROUPS):
            idx = np.where(lab == g)[0]
            reps[g] = idx[0] if len(idx) == 0 else idx[S[np.ix_(idx, idx)].sum(1).argmax()]
        gte = T[:, reps].argmax(1)
    else:  # group-sum similarity over all training rows
        G = np.stack([T[:, lab == g].sum(1) if (lab == g).any() else np.zeros(m) for g in range(GROUPS)], 1)
        gte = G.argmax(1)
    return lab, gte

t0 = time.time()
X, y, child = __import__("movement_lab").load("autocorr")
folds = __import__("movement_lab").folds(child, 1)
from movement_lab import standardize
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
print("groups tr:", len(set(gtr.tolist())), "test:", len(set(gte.tolist())), "time:", round(time.time()-t0,1))

t0 = time.time()
print("pam  :", score(cluster, sets=("autocorr",), seeds=(1,)))
print("best :", score(vote_links.__wrapped__ if hasattr(vote_links,'__wrapped__') else None, sets=(), seeds=()) if False else "")
```

```
script: scripts/step01.py
exit code: 0   time: 11.74 s
--- stdout ---
groups tr: 7 test: 7 time: 2.0
pam  : {'autocorr': 0.8263888888888888, 'mean': 0.8263888888888888}
best : 

```

## run_python compare PAM reading vs spectral reading vs best, on two sets, seed 1

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, pam, GROUPS, score, vote_links, load, folds, standardize

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T

def cluster_rep(Ztr, Zte, seed):
    S, T = ensemble(*np.clip(Ztr,-3,3), np.clip(Zte,-3,3)) if False else ensemble(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed)
    lab = pam(1.0 - S, GROUPS)
    reps = np.zeros(GROUPS, int)
    for g in range(GROUPS):
        idx = np.where(lab == g)[0]
        reps[g] = idx[0] if len(idx) == 0 else idx[S[np.ix_(idx, idx)].sum(1).argmax()]
    return lab, T[:, reps].argmax(1)

def cluster_sum(Ztr, Zte, seed):
    S, T = ensemble(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed)
    lab = pam(1.0 - S, GROUPS)
    m = len(Zte)
    G = np.stack([T[:, lab == g].sum(1) if (lab == g).any() else np.zeros(m) for g in range(GROUPS)], 1)
    return lab, G.argmax(1)

def cluster_spectral(Ztr, Zte, seed):  # baseline reading, same ensemble
    S, T = ensemble(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed)
    from movement_lab import top_vectors, unit_rows, kmeans
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

for s in ("autocorr", "spectr"):
    print(s, "rep :", score(cluster_rep, sets=(s,), seeds=(1,)))
    print(s, "sum :", score(cluster_sum, sets=(s,), seeds=(1,)))
    print(s, "spec:", score(cluster_spectral, sets=(s,), seeds=(1,)))
    print(s, "best:", score(vote_links, sets=(s,), seeds=(1,)) if False else "")
```

```
script: scripts/step02.py
exit code: 0   time: 55.75 s
--- stdout ---
autocorr rep : {'autocorr': 0.8263888888888888, 'mean': 0.8263888888888888}
autocorr sum : {'autocorr': 0.8240740740740741, 'mean': 0.8240740740740741}
autocorr spec: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}
autocorr best: 
spectr rep : {'spectr': 0.8865740740740741, 'mean': 0.8865740740740741}
spectr sum : {'spectr': 0.8958333333333334, 'mean': 0.8958333333333334}
spectr spec: {'spectr': 0.9837962962962963, 'mean': 0.9837962962962963}
spectr best: 

```

## score 30-map ensemble co-association read with PAM medoids instead of spectral k-means; test rows by similarity to densest medoid

```python
import numpy as np
from movement_lab import train_map, links, dist, pam, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    S, T = np.zeros((n, n)), np.zeros((m, n))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    lab = pam(1.0 - S, GROUPS)
    reps = np.zeros(GROUPS, int)
    for g in range(GROUPS):
        idx = np.where(lab == g)[0]
        reps[g] = idx[0] if len(idx) == 0 else idx[S[np.ix_(idx, idx)].sum(1).argmax()]
    return lab, T[:, reps].argmax(1)
```

```
mean 0.7778, best so far 0.8944 on the same seeds: -0.1167 (standard error 0.0074; children better / worse: 0 / 53)
  rqa       0.5764  (-0.0613)
  autocorr  0.8218  (-0.0845)
  spectr    0.8773  (-0.1042)
  mix       0.7905  (-0.1875)
  tsfresh   0.8229  (-0.1458)
time 27.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the same 30-map robust ensemble (size 8, 100 passes, features clipped to 3 sd), averaging the training-row co-association similarity S and the test-row similarity T exactly as vote_links does, but replacing the spectral-embedding + k-means reading with pam(1-S, k=7); training rows get the PAM groups, and test rows are placed by highest ensemble similarity to the densest row (medoid) of each group.

Scores: mean 0.7778 vs the current best 0.8944 on the same seeds — worse on every feature set (rqa -0.061, autocorr -0.085, spectr -0.104, mix -0.188, tsfresh -0.146) and worse on 53 of 54 children. A local check on two sets showed the same picture (spectral reading 0.898/0.984 vs PAM 0.826/0.887), and both test-placement variants (medoid argmax vs group-sum similarity) lost by similar margins, so the loss comes from the PAM grouping itself, not the placement step.

Most likely reason: pam(1-S) treats the co-association matrix as a plain distance matrix, so a row's group depends only on its distances to 7 medoids; the spectral reading instead uses the top eigenvectors of S, which encode the community structure of the whole similarity matrix and let k-means centres sit between dense clusters. Heavy-tailed, noisy features make 1-S a poor distance (medoids get pulled to outlier-dense regions), while the spectral embedding is robust to exactly that. PAM's medoids also force every training row into one of 7 fixed representatives, losing the graded similarity that the ensemble voting provides.
