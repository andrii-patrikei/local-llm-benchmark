# Mutual kNN graph for test assignment

After vote_links returns training groups, build a mutual k-nearest-neighbour graph on all 432+27 rows (train and test) in the clipped feature space using Manhattan distance with k=12. An edge exists between rows i and j only if j is in i's kNN and i is in j's kNN. For each test row, propagate the labels of its connected neighbours: assign the test row the majority label among all training rows reachable within 2 hops in this graph.

Why: Mutual kNN removes asymmetric edges that connect test rows to unrepresentative training points, giving a cleaner neighbourhood. Two-hop propagation aggregates evidence from a wider region without a global centroid, which should place test segments more accurately than single-hop or centroid-based methods.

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

## run_python Test mutual-kNN 2-hop propagation vs best.py on autocorr, 3 folds, seed 1

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits, dist
import best

def cluster_mutual(Ztr, Zte, seed, k=12):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links_res = __import__('movement_lab').vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    X = np.vstack([Ztr, Zte])
    n, ntr = len(X), len(Ztr)
    D = dist(X, X)                      # Manhattan
    thresh = np.partition(D, k, axis=1)[:, k]
    A = (D <= thresh[:, None]) & (D <= thresh[None, :])   # mutual kNN
    np.fill_diagonal(A, False)
    deg = A.sum(1)
    out = gte.copy()
    for t in range(n - ntr):
        i = ntr + t
        hop1 = np.flatnonzero(A[i])
        hop2 = np.flatnonzero(A[hop1].any(0))
        cand = np.union1d(hop1[hop1 < ntr], hop2[hop2 < ntr])
        if len(cand):
            counts = np.bincount(gtr[cand], minlength=8)
            out[t] = int(np.flatnonzero(counts == counts.max())[0])   # tie: lowest label
    return gtr, out, deg[ntr:], A[ntr:, :ntr].sum(1)

for s in ("autocorr",):
    X, y, child = load(s)
    for seed in (1,):
        for fi, te in enumerate(folds(child, seed)[:3]):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            t0 = time.time()
            gtr, gte, deg, mtr = cluster_mutual(Ztr, Zte, seed)
            t1 = time.time()
            h1 = hits(gtr, gte, y[tr], y[te])
            gtr2, gte2 = best.cluster(Ztr, Zte, seed)
            h2 = hits(gtr2, gte2, y[tr], y[te])
            print(f"fold{fi}: mutual {h1.mean():.3f}  best {h2.mean():.3f}  "
                  f"groups {len(set(gtr)|set(gte))}  test deg min/med {deg.min():.0f}/{np.median(deg):.0f} "
                  f"test mutual-train nbrs min/med {mtr.min():.0f}/{np.median(mtr):.0f}  t={t1-t0:.1f}s")

# determinism check
X, y, child = load("autocorr")
tr = np.setdiff1d(np.arange(len(y)), folds(child, 1)[0])
Ztr, Zte = standardize(X[tr], X[te])
a = cluster_mutual(Ztr, Zte, 1)[1]
b = cluster_mutual(Ztr, Zte, 1)[1]
print("deterministic:", np.array_equal(a, b))
```

```
script: scripts/step01.py
exit code: 0   time: 17.58 s
--- stdout ---
fold0: mutual 0.917  best 0.938  groups 7  test deg min/med 1/8 test mutual-train nbrs min/med 1/7  t=2.2s
fold1: mutual 0.938  best 0.938  groups 7  test deg min/med 3/9 test mutual-train nbrs min/med 2/7  t=2.2s
fold2: mutual 0.958  best 0.958  groups 7  test deg min/med 0/8 test mutual-train nbrs min/med 0/7  t=2.2s
deterministic: True

```

## run_python Compare simple vs weighted 2-hop propagation and best.py on 9 autocorr folds

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits, dist, vote_links

def mutual_graph(Ztr, Zte, k=12):
    X = np.vstack([Ztr, Zte]); n, ntr = len(X), len(Ztr)
    D = dist(X, X)
    thresh = np.partition(D, k, axis=1)[:, k]
    A = (D <= thresh[:, None]) & (D <= thresh[None, :])
    np.fill_diagonal(A, False)
    return A, n, ntr

def assign(A, n, ntr, gtr, mode):
    out = np.zeros(n - ntr, int)
    for t in range(n - ntr):
        i = ntr + t
        hop1 = np.flatnonzero(A[i]); hop1t = hop1[hop1 < ntr]
        hop2 = np.flatnonzero(A[hop1].any(0)); hop2t = hop2[hop2 < ntr]
        if mode == "simple":
            cand = np.union1d(hop1t, hop2t); w = np.ones(len(cand))
        else:  # hop1 weight 2, hop2-only weight 1
            cand = np.union1d(hop1t, hop2t)
            w = np.where(cand < 0, 1, np.where(np.isin(cand, hop1t), 2.0, 1.0))
        if len(cand):
            counts = np.bincount(gtr[cand], weights=w, minlength=8)
            out[t] = int(np.flatnonzero(counts == counts.max())[0])
    return out

X, y, child = load("autocorr")
res = {"A": [], "B": [], "best": []}
t0 = time.time()
for seed in (1,):
    for te in folds(child, seed):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        Ztrc, Ztec = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        gtr, gte0 = vote_links(Ztrc, Ztec, seed, maps=30, size=8, passes=100)
        A, n, ntr = mutual_graph(Ztrc, Ztec)
        res["A"].append(hits(gtr, assign(A, n, ntr, gtr, "simple"), y[tr], y[te]).mean())
        res["B"].append(hits(gtr, assign(A, n, ntr, gtr, "weighted"), y[tr], y[te]).mean())
        res["best"].append(hits(*vote_links(Ztrc, Ztec, seed, maps=30, size=8, passes=100), y[tr], y[te]).mean())
for k, v in res.items():
    print(k, "mean over 9 folds:", round(np.mean(v), 4), " per-fold:", [round(x,3) for x in v])
print("time", round(time.time()-t0,1))
```

```
script: scripts/step02.py
exit code: 0   time: 46.52 s
--- stdout ---
A mean over 9 folds: 0.8935  per-fold: [np.float64(0.917), np.float64(0.938), np.float64(0.938), np.float64(0.958), np.float64(0.875), np.float64(0.917), np.float64(0.812), np.float64(0.854), np.float64(0.833)]
B mean over 9 folds: 0.8935  per-fold: [np.float64(0.917), np.float64(0.938), np.float64(0.938), np.float64(0.958), np.float64(0.875), np.float64(0.917), np.float64(0.833), np.float64(0.854), np.float64(0.812)]
best mean over 9 folds: 0.8981  per-fold: [np.float64(0.938), np.float64(0.938), np.float64(0.958), np.float64(0.958), np.float64(0.854), np.float64(0.938), np.float64(0.833), np.float64(0.854), np.float64(0.812)]
time 46.4

```

## score vote_links + mutual kNN (k=12, Manhattan) 2-hop majority propagation for test rows

```python
import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    X = np.vstack([Ztr, Zte])
    n, ntr = len(X), len(Ztr)
    D = dist(X, X)                                   # Manhattan on all rows
    k = 12
    thresh = np.partition(D, k, axis=1)[:, k]        # k-th smallest distance
    A = (D <= thresh[:, None]) & (D <= thresh[None, :])   # mutual kNN edges
    np.fill_diagonal(A, False)
    out = gte.copy()
    for t in range(n - ntr):
        i = ntr + t
        hop1 = np.flatnonzero(A[i])
        hop2 = np.flatnonzero(A[hop1].any(0))
        cand = np.union1d(hop1[hop1 < ntr], hop2[hop2 < ntr])   # training rows within 2 hops
        if len(cand):
            counts = np.bincount(gtr[cand], minlength=8)
            out[t] = int(np.flatnonzero(counts == counts.max())[0])   # tie: lowest label
    return gtr, out
```

```
It failed after 40.3 s:
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/judge/judge_168/runner.py", line 23, in <module>
    work(int(sys.argv[1]), int(sys.argv[2]))
    ~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/judge/judge_168/runner.py", line 17, in work
    raise ValueError("the group of a test row changed when other test rows were left out")
ValueError: the group of a test row changed when other test rows were left out
Score calls left: 2.
```

## run_python Test train-only mutual kNN 2-hop propagation vs best on 9 autocorr folds + independence check

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits, dist, vote_links

def cluster_mutual_train(Ztr, Zte, seed, k=12):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    ntr = len(Ztr)
    Dtt = dist(Ztr, Ztr)
    thresh = np.partition(Dtt, k, axis=1)[:, k]          # distance to k-th nearest training row
    At = (Dtt <= thresh[:, None]) & (Dtt <= thresh[None, :])
    np.fill_diagonal(At, False)
    Dte = dist(Zte, Ztr)
    tthr = np.partition(Dte, k, axis=1)[:, k]
    E = (Dte <= tthr[:, None]) & (Dte.T <= thresh[None, :])   # mutual test<->train edges
    out = gte.copy()
    for t in range(len(Zte)):
        hop1 = np.flatnonzero(E[t])
        if len(hop1):
            hop2 = np.flatnonzero(At[hop1].any(0))
            cand = np.union1d(hop1, hop2)
            counts = np.bincount(gtr[cand], minlength=8)
            out[t] = int(np.flatnonzero(counts == counts.max())[0])
    return gtr, out, E.sum(1)

X, y, child = load("autocorr")
res = {"mutual": [], "best": []}
nedges = []
t0 = time.time()
for te in folds(child, 1):
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    gtr, out, deg = cluster_mutual_train(Ztr, Zte, 1)
    res["mutual"].append(hits(gtr, out, y[tr], y[te]).mean())
    res["best"].append(hits(*vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100), y[tr], y[te]).mean())
    nedges.append(deg)
for k2, v in res.items():
    print(k2, "mean:", round(np.mean(v), 4), [round(x,3) for x in v])
print("test mutual-train edges min/med/max:", min(min(e) for e in nedges), np.median(np.concatenate(nedges)), max(max(e) for e in nedges))
print("time", round(time.time()-t0,1))

# independence check: leave out half the test rows, groups of kept rows must not change
te = folds(child, 1)[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
keep = np.arange(0, len(Zte), 2)
_, full, _ = cluster_mutual_train(Ztr, Zte, 1)
_, sub, _ = cluster_mutual_train(Ztr, Zte[keep], 1)
print("independent of other test rows:", np.array_equal(full[keep], sub))
```

```
script: scripts/step03.py
exit code: 1   time: 2.49 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_301/scripts/step03.py", line 32, in <module>
    gtr, out, deg = cluster_mutual_train(Ztr, Zte, 1)
                    ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_301/scripts/step03.py", line 14, in cluster_mutual_train
    E = (Dte <= tthr[:, None]) & (Dte.T <= thresh[None, :])   # mutual test<->train edges
                                  ^^^^^^^^^^^^^^^^^^^^^^^^
ValueError: operands could not be broadcast together with shapes (384,48) (1,384) 

```

## run_python Fixed train-only mutual kNN 2-hop propagation vs best on 9 autocorr folds + independence

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits, dist, vote_links

def cluster_mutual_train(Ztr, Zte, seed, k=12):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    ntr = len(Ztr)
    Dtt = dist(Ztr, Ztr)
    thresh = np.partition(Dtt, k, axis=1)[:, k]          # distance to k-th nearest training row
    At = (Dtt <= thresh[:, None]) & (Dtt <= thresh[None, :])
    np.fill_diagonal(At, False)
    Dte = dist(Zte, Ztr)
    tthr = np.partition(Dte, k, axis=1)[:, k]
    E = (Dte <= tthr[:, None]) & (Dte <= thresh[None, :])   # mutual test<->train edges
    out = gte.copy()
    for t in range(len(Zte)):
        hop1 = np.flatnonzero(E[t])
        if len(hop1):
            hop2 = np.flatnonzero(At[hop1].any(0))
            cand = np.union1d(hop1, hop2)
            counts = np.bincount(gtr[cand], minlength=8)
            out[t] = int(np.flatnonzero(counts == counts.max())[0])
    return gtr, out, E.sum(1)

X, y, child = load("autocorr")
res = {"mutual": [], "best": []}
degs = []
t0 = time.time()
for te in folds(child, 1):
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    gtr, out, deg = cluster_mutual_train(Ztr, Zte, 1)
    res["mutual"].append(hits(gtr, out, y[tr], y[te]).mean())
    res["best"].append(hits(*vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100), y[tr], y[te]).mean())
    degs.append(deg)
for k2, v in res.items():
    print(k2, "mean:", round(np.mean(v), 4), [round(x,3) for x in v])
alldeg = np.concatenate(degs)
print("test mutual-train edges min/med/max:", alldeg.min(), np.median(alldeg), alldeg.max())
print("time", round(time.time()-t0,1))

te = folds(child, 1)[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
keep = np.arange(0, len(Zte), 2)
_, full, _ = cluster_mutual_train(Ztr, Zte, 1)
_, sub, _ = cluster_mutual_train(Ztr, Zte[keep], 1)
print("independent of other test rows:", np.array_equal(full[keep], sub))
```

```
script: scripts/step04.py
exit code: 0   time: 49.23 s
--- stdout ---
mutual mean: 0.8981 [np.float64(0.917), np.float64(0.917), np.float64(0.958), np.float64(0.979), np.float64(0.854), np.float64(0.917), np.float64(0.812), np.float64(0.875), np.float64(0.854)]
best mean: 0.8981 [np.float64(0.938), np.float64(0.938), np.float64(0.958), np.float64(0.958), np.float64(0.854), np.float64(0.938), np.float64(0.833), np.float64(0.854), np.float64(0.812)]
test mutual-train edges min/med/max: 0 9.0 13
time 45.2
independent of other test rows: True

```

## score Mutual kNN (k=12) restricted to test<->training edges, 2-hop majority via training graph; per-row independent

```python
import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    k = 12
    Dtt = dist(Ztr, Ztr)                                  # Manhattan, training rows only
    thresh = np.partition(Dtt, k, axis=1)[:, k]           # distance to the k-th nearest training row
    At = (Dtt <= thresh[:, None]) & (Dtt <= thresh[None, :])   # mutual kNN graph among training rows
    np.fill_diagonal(At, False)
    Dte = dist(Zte, Ztr)
    tthr = np.partition(Dte, k, axis=1)[:, k]
    E = (Dte <= tthr[:, None]) & (Dte <= thresh[None, :])      # mutual test<->train edges
    out = gte.copy()
    for t in range(len(Zte)):
        hop1 = np.flatnonzero(E[t])                      # mutual training neighbours of the test row
        if len(hop1):
            hop2 = np.flatnonzero(At[hop1].any(0))       # their mutual training neighbours
            cand = np.union1d(hop1, hop2)
            counts = np.bincount(gtr[cand], minlength=8)
            out[t] = int(np.flatnonzero(counts == counts.max())[0])   # tie: lowest label
    return gtr, out
```

```
mean 0.8856, best so far 0.8944 on the same seeds: -0.0088 (standard error 0.0025; children better / worse: 9 / 24)
  rqa       0.6273  (-0.0104)
  autocorr  0.8947  (-0.0116)
  spectr    0.9676  (-0.0139)
  mix       0.9711  (-0.0069)
  tsfresh   0.9676  (-0.0012)
time 28.7 s. Score calls left: 1.
```

## finish 

```
Done.
```

## Summary

Built the mutual-kNN test-assignment idea on top of vote_links (current best, 0.8944). The faithful version (mutual kNN on all 432+27 rows, Manhattan, k=12, majority label of training rows within 2 hops) was rejected by the scorer: a test row's group must not depend on the other test rows, and mutual kNN thresholds/hop-2 paths change when test rows are dropped. I adapted it to the constraint: mutual edges only between each test row and training rows (both directions checked against k=12 nearest), hop-2 propagation through a training-only mutual kNN graph, plain majority with lowest-label tie-break. Locally it was exact parity with best.py on autocorr (0.8981 vs 0.8981 over 9 folds), but the scorer judged it clearly worse across all five sets: mean 0.8856 vs 0.8944 (-0.0088, SE 0.0025; worse on rqa -0.010, autocorr -0.012, spectr -0.014, mix -0.007, tsfresh -0.001; 9 children better / 24 worse). The weighted variant (hop-1 weight 2) made no difference locally. Likely reason: the 2-hop majority pool pulls in training rows that are two steps away in feature space, diluting the nearest-neighbour evidence, and the hard k=12 mutual cutoff plus a flat majority vote throws away the graded similarity information that vote_links' spectral embedding aggregates smoothly; some test rows also have zero mutual edges and fall back to the centroid assignment. (Why the loss concentrates on rqa/spectr is a guess — not tested.)
