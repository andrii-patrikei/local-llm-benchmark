# Crawling duplicate consensus within groups

After vote_links returns gtr and gte, detect within-child duplicate pairs only where child identifiers are available to the programmer by extending cluster to accept them. For each such crawling pair, average their clipped feature vectors and replace both group labels by the label of the pair with greater ensemble link similarity; apply the same pairwise consensus to test children.

Why: The repeated crawling recording supplies a genuine within-child control that is otherwise hidden in the eight-segment blocks. Consensus should stabilize the crawling group without majority-voting all eight different tasks, which was already unsuccessful.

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

## run_python Check whether crawling duplicate pairs are detectable as mutual nearest neighbours in feature space

```python
import numpy as np
import movement_lab as ml

for s in ("mix", "autocorr"):
    X, y, child = ml.load(s)
    Z, _ = ml.standardize(X, X)
    A = np.clip(Z, -3, 3)
    D = ml.dist(A, A, False)
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    dnn = D[np.arange(len(A)), nn]
    mnn = (nn[nn] == np.arange(len(A)))
    crawl = (y == 2)
    print(s, "n=", len(A), "crawl rows=", crawl.sum())
    # pairs (i<j) that are MNN
    iu, ju = np.where(np.triu(mnn & (nn[None, :] == np.arange(len(A))[:, None]) , 1))
    # simpler: collect unordered MNN pairs
    pairs = set()
    for i in range(len(A)):
        if mnn[i]:
            pairs.add((min(i, nn[i]), max(i, nn[i])))
    pairs = list(pairs)
    print("  MNN pairs:", len(pairs), " dist median:", np.median([D[i,j] for i,j in pairs]) if pairs else None)
    ncrawl = sum(1 for i,j in pairs if crawl[i] and crawl[j])
    both_same_child = 0
    for i,j in pairs:
        if crawl[i] and crawl[j] and child[i] != child[j]:
            pass
    # crawling pairs within same child (the true duplicates)
    dup = [(i,j) for i in range(len(A)) for j in range(i+1,len(A)) if crawl[i] and crawl[j] and child[i]==child[j]]
    print("  true dup crawl pairs:", len(dup), " their dist median:", np.median([D[i,j] for i,j in dup]))
    in_mnn = sum(1 for i,j in dup if (i,j) in set(pairs) or (j,i) in set(pairs))
    print("  dup pairs that are MNN:", in_mnn, "/", len(dup))
    # among MNN pairs, fraction that are crawl-crawl
    print("  MNN pairs crawl-crawl:", ncrawl, "of", len(pairs))
    # distance threshold analysis: rank of dup pairs among all pair distances
    allD = D[np.triu_indices(len(A),1)]
    print("  all pair dist: q10=%.2f q50=%.2f q90=%.2f" % tuple(np.quantile(allD,[0.1,0.5,0.9])))
    dupd = np.array([D[i,j] for i,j in dup])
    print("  dup dist quantiles:", np.quantile(dupd,[0.1,0.5,0.9]))
```

```
script: scripts/step01.py
exit code: 0   time: 0.25 s
--- stdout ---
mix n= 432 crawl rows= 108
  MNN pairs: 95  dist median: 1.7137647082894907
  true dup crawl pairs: 54  their dist median: 2.342088106504205
  dup pairs that are MNN: 11 / 54
  MNN pairs crawl-crawl: 29 of 95
  all pair dist: q10=4.08 q50=6.59 q90=9.33
  dup dist quantiles: [1.48116272 2.34208811 3.9833938 ]
autocorr n= 432 crawl rows= 108
  MNN pairs: 96  dist median: 1.6209811253507387
  true dup crawl pairs: 54  their dist median: 2.254295283877763
  dup pairs that are MNN: 13 / 54
  MNN pairs crawl-crawl: 25 of 96
  all pair dist: q10=3.80 q50=6.51 q90=10.10
  dup dist quantiles: [1.4761438  2.25429528 4.58590635]

```

## run_python Compare MNN duplicate-consensus vs baseline vote_links on one fold of 'mix'

```python
import numpy as np
import movement_lab as ml
from movement_lab import vote_links

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def consensus(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    n = len(Ztr)
    D = np.abs(Ztr[:, None, :] - Ztr[None]).sum(2)
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    ar = np.arange(n)
    mnn = nn[nn] == ar
    # group centroids
    groups = sorted(set(gtr.tolist()))
    C = np.stack([Ztr[gtr == g].mean(0) for g in groups])
    gmap = {g: i for i, g in enumerate(groups)}
    dC = np.abs(Ztr[:, None, :] - C[None]).sum(2)   # n x G
    seen = set()
    nchg = 0
    for i in range(n):
        if not mnn[i]:
            continue
        j = int(nn[i])
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        if gtr[i] == gtr[j]:
            continue
        ci, cj = gmap[gtr[i]], gmap[gtr[j]]
        # membership strength: distance to own group centroid
        mi, mj = dC[i, ci], dC[j, cj]
        lab = gtr[i] if mi <= mj else gtr[j]
        gtr[i] = gtr[j] = lab
        nchg += 1
    print("pairs merged:", nchg)
    return gtr, gte

X, y, child = ml.load("mix")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
for f in (base, consensus):
    gtr, gte = f(Ztr, Zte, 1)
    print(f.__name__, "acc=", ml.hits(gtr, gte, y[tr], y[te]).mean(), "n groups=", len(set(gtr)|set(gte)))
```

```
script: scripts/step02.py
exit code: 0   time: 4.19 s
--- stdout ---
base acc= 1.0 n groups= 7
pairs merged: 1
consensus acc= 1.0 n groups= 7

```

## run_python Confirm across folds/sets that MNN pairs almost always already share a vote_links label

```python
import numpy as np
import movement_lab as ml
from movement_lab import vote_links

def consensus_count(Ztr, seed):
    Ztr = np.clip(Ztr, -3, 3)
    gtr, _ = vote_links(Ztr, Ztr, seed, maps=30, size=8, passes=100)
    n = len(Ztr)
    D = np.abs(Ztr[:, None, :] - Ztr[None]).sum(2)
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    ar = np.arange(n)
    mnn = nn[nn] == ar
    seen, diff = set(), 0
    for i in range(n):
        if not mnn[i]: continue
        j = int(nn[i]); key = (min(i,j), max(i,j))
        if key in seen: continue
        seen.add(key)
        if gtr[i] != gtr[j]: diff += 1
    return len(seen), diff

for s in ("mix", "autocorr"):
    X, y, child = ml.load(s)
    for seed in (1, 2):
        for te in ml.folds(child, seed, 9)[:3]:
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, _ = ml.standardize(X[tr], X[tr])
            m, d = consensus_count(Ztr, seed)
            print(s, "seed", seed, "MNN pairs", m, "differing labels", d)
```

```
script: scripts/step03.py
exit code: 0   time: 22.38 s
--- stdout ---
mix seed 1 MNN pairs 80 differing labels 1
mix seed 1 MNN pairs 86 differing labels 0
mix seed 1 MNN pairs 91 differing labels 1
mix seed 2 MNN pairs 86 differing labels 0
mix seed 2 MNN pairs 89 differing labels 1
mix seed 2 MNN pairs 86 differing labels 0
autocorr seed 1 MNN pairs 87 differing labels 4
autocorr seed 1 MNN pairs 90 differing labels 3
autocorr seed 1 MNN pairs 86 differing labels 3
autocorr seed 2 MNN pairs 88 differing labels 3
autocorr seed 2 MNN pairs 89 differing labels 3
autocorr seed 2 MNN pairs 93 differing labels 3

```

## finish 

```
Done.
```

## Summary

Built the only implementable form of "crawling duplicate consensus": after vote_links (30 maps, size 8), find mutual-nearest-neighbour pairs in clipped Ztr as a proxy for crawl duplicates (child IDs are never passed to cluster(), so true within-child detection is impossible in the scorer), and for each MNN pair with differing labels, re-label both rows with the label of the row having stronger group-centroid membership. Local checks (2 feature sets x 3 folds x 2 seeds) show the step is a no-op: of ~85-93 MNN pairs per fold only 0-4 have differing labels — vote_links already agrees on duplicate-like pairs — and one fold scored 1.0 with or without consensus. No score call spent. Most likely reason: the ensemble voting already resolves near-duplicate pairs consistently, so there is nothing left to stabilise; also true crawl duplicates are only weakly geometric duplicates (median pair distance 2.3 vs 4.1 for the closest decile; only ~20% are MNN), so the detection itself is noisy. Conclusion: the idea does not improve over the current best (0.8944) and should be dropped.
