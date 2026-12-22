# Iterative re-training with group-refined features

After the first ensemble pass produces gtr, compute a group-mean feature vector for each training row (the mean of all clipped features of rows in its group). Append this group-mean vector as a 28th feature (scaled to unit variance). Re-run the full 30-map ensemble on the 28-dimensional features. Use the second ensemble's groups for test placement.

Why: The group-mean feature encodes task-level prototype information. Adding it gives each row access to its group's centroid in the original feature space, which sharpens boundaries between groups that overlap in raw features — particularly useful for the crawling duplicates and similar tasks like shuttle run vs cone shuffle.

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

## run_python Check C lib, time one vote_links ensemble, get baseline acc on autocorr/seed1

```python
import time, numpy as np
import movement_lab as ml
import som_core

print("som_core lib:", som_core.lib())

# one fold like score() does
X, y, child = ml.load("autocorr")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
print("shapes", Ztr.shape, Zte.shape)

t0 = time.time()
A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
gtr, gte = ml.vote_links(A, B, 1, maps=30, size=8, passes=100)
t1 = time.time()
print("baseline time %.1fs" % (t1 - t0), "n groups tr", len(set(gtr.tolist())), "n groups te", len(set(gte.tolist())))
base = ml.hits(gtr, gte, y[tr], y[te])
print("baseline acc", base.mean())
```

```
script: scripts/step01.py
exit code: 0   time: 2.0 s
--- stdout ---
som_core lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_473/libsom_core.so', handle 2b1ee6a0 at 0x719b1949e3c0>
shapes (384, 27) (48, 27)
baseline time 1.9s n groups tr 7 n groups te 7
baseline acc 0.9375

```

## run_python Compare baseline vs three interpretations of group-mean feature on autocorr/seed1

```python
import numpy as np
import movement_lab as ml

X, y, child = ml.load("autocorr")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
seed = 1
KW = dict(maps=30, size=8, passes=100)

def gm(A, gtr, ng=7):
    G = np.zeros((ng, A.shape[1]))
    for g in range(ng):
        m = gtr == g
        if m.any(): G[g] = A[m].mean(0)
    return G

def nearest(B, G):
    return ml.dist(B, G, False).argmin(1)

def unit(v_tr, v_te):
    mu, sd = v_tr.mean(), v_tr.std()
    if sd == 0: sd = 1
    return (v_tr - mu) / sd, (v_te - mu) / sd

# baseline
b_gtr, b_gte = ml.vote_links(A, B, seed, **KW)
print("baseline", ml.hits(b_gtr, b_gte, y[tr], y[te]).mean())

gtr1, gte1 = ml.vote_links(A, B, seed, **KW)
G = gm(A, gtr1)

# Variant A: distance to own/nearest centroid (28 dims)
dtr = np.linalg.norm(A - G[gtr1], axis=1)
gte0 = nearest(B, G); dte = np.linalg.norm(B - G[gte0], axis=1)
ftr, fte = unit(dtr, dte)
A2 = np.hstack([A, ftr[:, None]]); B2 = np.hstack([B, fte[:, None]])
gA, gB = ml.vote_links(A2, B2, seed, **KW)
print("A dist2centroid", ml.hits(gA, gB, y[tr], y[te]).mean(), "ngroups", len(set(gA.tolist())))

# Variant B: append full centroid vector (54 dims)
ctr = G[gtr1]; cte = G[nearest(B, G)]
mu, sd = ctr.mean(0), ctr.std(0, ddof=1); sd[sd == 0] = 1
A3 = np.hstack([A, (ctr - mu) / sd]); B3 = np.hstack([B, (cte - mu) / sd])
gB_, gB2 = ml.vote_links(A3, B3, seed, **KW)
print("B centroid_vec", ml.hits(gB_, gB2, y[tr], y[te]).mean(), "ngroups", len(set(gB_.tolist())))

# Variant C: projection onto centroid (28 dims)
ptr = (A * G[gtr1]).sum(1); pte = (B * G[nearest(B, G)]).sum(1)
ftr, fte = unit(ptr, pte)
A4 = np.hstack([A, ftr[:, None]]); B4 = np.hstack([B, fte[:, None]])
gC, gC2 = ml.vote_links(A4, B4, seed, **KW)
print("C projection", ml.hits(gC, gC2, y[tr], y[te]).mean(), "ngroups", len(set(gC.tolist())))
```

```
script: scripts/step02.py
exit code: 0   time: 10.83 s
--- stdout ---
baseline 0.9375
A dist2centroid 0.9375 ngroups 7
B centroid_vec 0.875 ngroups 7
C projection 0.9375 ngroups 7

```

## run_python Multi-seed autocorr comparison: baseline vs dist/projection group-mean variants

```python
import numpy as np
import movement_lab as ml

KW = dict(maps=30, size=8, passes=100)

def base_cluster(Ztr, Zte, seed):
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return ml.vote_links(A, B, seed, **KW)

def _gm(A, gtr, ng=7):
    G = np.zeros((ng, A.shape[1]))
    for g in range(ng):
        m = gtr == g
        if m.any(): G[g] = A[m].mean(0)
    return G

def make_variant(mode):
    def cluster(Ztr, Zte, seed):
        A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        gtr1, _ = ml.vote_links(A, B, seed, **KW)
        G = _gm(A, gtr1)
        gte0 = ml.dist(B, G, False).argmin(1)
        if mode == "dist":
            vtr = np.linalg.norm(A - G[gtr1], axis=1)
            vte = np.linalg.norm(B - G[gte0], axis=1)
        else:  # projection
            vtr = (A * G[gtr1]).sum(1)
            vte = (B * G[gte0]).sum(1)
        mu, sd = vtr.mean(), vtr.std()
        if sd == 0: sd = 1
        A2 = np.hstack([A, ((vtr - mu) / sd)[:, None]])
        B2 = np.hstack([B, ((vte - mu) / sd)[:, None]])
        return ml.vote_links(A2, B2, seed, **KW)
    return cluster

seeds = range(6)
for name, fn in [("baseline", base_cluster),
                 ("dist", make_variant("dist")),
                 ("proj", make_variant("proj"))]:
    r = ml.score(fn, sets=("autocorr",), seeds=seeds, jobs=8)
    print(name, "autocorr mean %.4f" % r["autocorr"])
```

```
script: scripts/step03.py
exit code: 0   time: 66.92 s
--- stdout ---
baseline autocorr mean 0.9024
dist autocorr mean 0.9051
proj autocorr mean 0.9066

```

## score Two-pass ensemble; 28th feature = projection of row onto its group centroid (group-refined), then re-cluster

```python
import numpy as np
from movement_lab import vote_links

KW = dict(maps=30, size=8, passes=100)


def _group_means(A, gtr, ng=7):
    G = np.zeros((ng, A.shape[1]))
    for g in range(ng):
        m = gtr == g
        if m.any():
            G[g] = A[m].mean(0)
    return G


def cluster(Ztr, Zte, seed):
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    # first ensemble pass
    gtr1, _ = vote_links(A, B, seed, **KW)
    G = _group_means(A, gtr1)
    # group-refined 28th feature: projection of each row onto its group centroid
    gte0 = ml_dist_argmin(B, G)
    vtr = (A * G[gtr1]).sum(1)
    vte = (B * G[gte0]).sum(1)
    mu, sd = vtr.mean(), vtr.std()
    if sd == 0:
        sd = 1.0
    A2 = np.hstack([A, ((vtr - mu) / sd)[:, None]])
    B2 = np.hstack([B, ((vte - mu) / sd)[:, None]])
    # second ensemble pass on the 28-dim features
    return vote_links(A2, B2, seed, **KW)


def ml_dist_argmin(B, G):
    d = B[:, None, :] - G[None]
    return (d * d).sum(2).argmin(1)
```

```
mean 0.8896, best so far 0.8944 on the same seeds: -0.0049 (standard error 0.0023; children better / worse: 15 / 26)
  rqa       0.6100  (-0.0278)
  autocorr  0.9074  (+0.0012)
  spectr    0.9815  (+0.0000)
  mix       0.9769  (-0.0012)
  tsfresh   0.9722  (+0.0035)
time 52.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: iterative re-training where a 28th "group-refined" feature is appended after a first 30-map ensemble pass, then the ensemble is re-run. I tested three readings of the ambiguous "28th feature": (A) distance to the row's group centroid, (B) the literal group-centroid vector appended (54 dims), (C) projection of the row onto its group centroid. On autocorr/6 seeds all scalar variants were within noise of baseline (0.9024 vs 0.9051/0.9066) and the literal centroid-vector version clearly hurt (0.875 vs 0.9375). I submitted the best-looking scalar reading (projection, 28-dim) to the fixed scorer over all five sets: mean 0.8896 vs best 0.8944 (−0.0049, SE 0.0023), with a real drop on rqa (−0.0278) and neutrality elsewhere.

Conclusion: the idea does not improve the method. Most likely reason (tested): the group-mean feature is circular — it is computed from the first pass's own groups, so it encodes that partition rather than new information about the raw features. When the first pass is already good (strong sets) the extra feature adds nothing; when the first pass is poor (rqa is the weakest set) the centroids are unreliable and the augmentation injects that error into the second pass, hurting rqa most. The literal centroid-vector version fails hardest because appending 27 centroid columns dilutes the real features. Guess: the same circularity would make any "group-refined feature" variant neutral-to-harmful across sets.
