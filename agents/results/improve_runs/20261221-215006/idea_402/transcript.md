# Weight maps by training reconstruction quality

Train the 30 maps at 8×8 with 100 passes as currently done. After each map finishes, compute its reconstruction quality: for each training row, find the distance to its winning prototype; average these distances across all rows to get map_quality_m (lower is better). Weight each map's co-association matrix by exp(-(map_quality_m - min_quality) / std_quality), where std_quality is the standard deviation of the 30 quality values. Use the weighted average of co-association matrices for the spectral reading.

Why: Maps that place prototypes more tightly around the data capture cleaner cluster structure; weighting by reconstruction quality lets the co-association matrix be dominated by the best-fitting maps, improving the spectral signal without changing the ensemble size or architecture.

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

## run_python test weighted vote on mix, seed 0

```python
import numpy as np, time
from movement_lab import load, standardize, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, score

def weighted_vote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Qs, As, Bs, quals = [], [], [], np.zeros(maps)
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        d = dist(Ztr, W)
        a = d.argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Qs.append(C / dd[:, None] / dd); As.append(a); Bs.append(b)
        quals[i] = d.min(1).mean()
    w = np.exp(-(quals - quals.min()) / max(quals.std(), 1e-12))
    w /= w.sum()
    S = sum(wi * Q[np.ix_(ai, ai)] for wi, Q, ai in zip(w, Qs, As))
    T = sum(wi * Q[np.ix_(bi, ai)] for wi, Q, ai, bi in zip(w, Qs, As, Bs))
    wv, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / wv)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0=time.time()
X, y, child = load("mix")
folds = __import__("movement_lab").folds(child, 0)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
gtr, gte = weighted_vote(Ztr, Zte, 0)
print("groups:", len(set(gtr)|set(gte)), "time", round(time.time()-t0,1))
from movement_lab import hits
print("acc", hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step01.py
exit code: 0   time: 1.82 s
--- stdout ---
groups: 7 time 1.7
acc [ True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True False  True  True  True  True  True]

```

## score vote_links ensemble with co-association matrices weighted by map reconstruction quality

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Qs, As, Bs, quals = [], [], [], np.zeros(maps)
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        d = dist(Ztr, W)
        a = d.argmin(1)
        Bs.append(dist(Zte, W).argmin(1)); As.append(a)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Qs.append(C / dd[:, None] / dd)
        quals[i] = d.min(1).mean()
    w = np.exp(-(quals - quals.min()) / max(quals.std(), 1e-12))
    w /= w.sum()
    S = sum(wi * Q[np.ix_(ai, ai)] for wi, Q, ai in zip(w, Qs, As))
    T = sum(wi * Q[np.ix_(bi, ai)] for wi, Q, ai, bi in zip(w, Qs, As, Bs))
    wv, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / wv)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8921, best so far 0.8944 on the same seeds: -0.0023 (standard error 0.0022; children better / worse: 15 / 17)
  rqa       0.6262  (-0.0116)
  autocorr  0.9062  (+0.0000)
  spectr    0.9838  (+0.0023)
  mix       0.9792  (+0.0012)
  tsfresh   0.9653  (-0.0035)
time 25.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built a quality-weighted ensemble: same 30 robust 8x8 maps (100 passes) as the best method, but each map's co-association matrix Q is weighted by exp(-(mean winner-distance - min)/sd) over the 30 maps before the spectral reading and test assignment. Scored 0.8921 mean vs 0.8944 for the current best (-0.0023, standard error 0.0022): a wash, slightly negative — worse on rqa (-0.012) and tsfresh (-0.004), tiny gains on spectr/mix. Likely reason: with 30 maps of the same architecture the reconstruction-quality spread is small and nearly unrelated to how well a map's node links reflect task structure, so the weights just sharpen the vote without adding information (guess: the useful maps are the diverse ones, not the tight-fitting ones). No improvement, so I did not try to rescue it.
