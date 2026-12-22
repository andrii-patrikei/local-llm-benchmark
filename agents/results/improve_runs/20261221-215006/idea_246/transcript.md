# Nearest training prototypes for test rows

After vote_links gives training groups, build one prototype per group from its nearest training segments to the group medoid, using Manhattan distance. Assign each test segment to the prototype with the smallest Manhattan distance rather than relying on vote_links' internal test placement.

Why: The map is already good; test placement can be sharpened by using compact local group cores instead of broad or noisy test-link assignments.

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

## run_python list movement_lab functions

```python
import movement_lab
print([n for n in dir(movement_lab) if not n.startswith('_')])
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']

```

## run_python compare core-prototype test placement vs baseline on autocorr seed 1

```python
import numpy as np, time
from movement_lab import vote_links, dist, load, standardize, folds, hits, GROUPS

def make_cluster(core_frac):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        lab, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        protos = []
        for g in sorted(set(lab.tolist())):
            rows = np.where(lab == g)[0]
            D = dist(Ztr[rows], Ztr[rows])
            med = rows[D.sum(1).argmin()]
            dmed = dist(Ztr[rows], Ztr[med:med+1])[:, 0]
            k = max(5, int(len(rows) * core_frac))
            core = rows[np.argsort(dmed)[:k]]
            protos.append(Ztr[core].mean(0))
        P = np.asarray(protos)
        return lab, dist(Zte, P).argmin(1)
    return cluster

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
parts = []
for seed in (1,):
    for te in folds(child, seed):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        parts.append((Ztr, Zte, y[tr], y[te]))

t0 = time.time()
ok = [hits(*base(*p[:2], 1), p[2], p[3]) for p in parts]
print("base autocorr seed1:", np.mean(ok), f"{time.time()-t0:.1f}s")

for frac in (0.15, 0.33, 0.5):
    c = make_cluster(frac)
    ok = [hits(*c(*p[:2], 1), p[2], p[3]) for p in parts]
    print(f"core frac {frac}:", np.mean(ok))
```

```
script: scripts/step02.py
exit code: 0   time: 70.56 s
--- stdout ---
base autocorr seed1: 0.8981481481481481 19.1s
core frac 0.15: 0.8587962962962963
core frac 0.33: 0.875
core frac 0.5: 0.8726851851851852

```

## finish 

```
Done.
```

## Summary

Built: after vote_links (maps=30, size=8, passes=100) assigns training groups, each group's prototype was made as the mean of its core — the training segments nearest (Manhattan) to the group's medoid — and test rows were assigned to the closest prototype by Manhattan distance, replacing vote_links' spectral test placement. Tested on autocorr, seed 1 (9 child-folded splits): baseline vote_links = 0.898; core prototypes gave 0.859 (15% core), 0.875 (33%), 0.873 (50%). Every core size was clearly worse than the baseline (2-4 points, well above the ~0.005-0.012 seed noise), so no score call was made and the idea was not rescued with variants. Likely reason: vote_links' test placement projects test rows through the same averaged link similarity into the spectral space and matches them to k-means centres, which uses the whole similarity structure of the 30 maps; a single compact core mean per group throws that away and is sensitive to which few segments happen to sit near the medoid, so test rows drift to the wrong group. Guess: the loss is mainly from discarding the multi-map similarity aggregation, not from the Manhattan distance itself.
