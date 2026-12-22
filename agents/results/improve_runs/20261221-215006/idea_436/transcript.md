# Consensus node-level spectral reading

Rebuild the 30 maps and average their 64x64 link matrices rather than expanding them into row co-association matrices. Use top_vectors and kmeans on the averaged node graph to obtain seven node groups, then assign every training and test row to the group of its winning node in each map, averaging those node-group votes.

Why: Node links were already the successful way to read a robust map, while row co-association can dilute that structure. Consensus at the node level also avoids trusting one map's sparse winning-node assignment for test placement.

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

## run_python Time and rough accuracy: current best vs consensus node-level method on autocorr folds

```python
import time
import numpy as np
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, hits

MAPS, SIZE, PASSES = 30, 8, 100
G = ml.GROUPS

try:
    import som_core
    print("som_core lib available:", som_core.lib() is not None)
except Exception as e:
    print("no som_core:", e)


def match_perm(Wm, W0):
    """Greedy one-to-one matching: for each map-0 node, the nearest unused map-m prototype."""
    D = np.ascontiguousarray(dist(Wm, W0, True).T)   # D[j, i] = dist(W0[j], Wm[i])
    n, m = len(W0), len(Wm)
    perm = np.full(n, -1, dtype=int)
    used = np.zeros(m, bool)
    for idx in np.argsort(D.ravel(), kind='stable'):
        j, i = divmod(int(idx), m)
        if perm[j] == -1 and not used[i]:
            perm[j] = i
            used[i] = True
            if np.all(perm >= 0):
                break
    return perm


def consensus(Ztr, Zte, seed, diag=0.0):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Ws = [train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES) for i in range(MAPS)]
    Cbar = np.zeros((SIZE * SIZE, SIZE * SIZE))
    perms = []
    for i in range(MAPS):
        C = links(Ztr, Ws[i])
        p = np.arange(SIZE * SIZE) if i == 0 else match_perm(Ws[i], Ws[0])
        perms.append(p)
        Cbar += C[np.ix_(p, p)]
    Cbar /= MAPS
    if diag > 0:
        Cbar += diag * np.eye(SIZE * SIZE)
    U = top_vectors(Cbar + 1e-9, G)[1]
    lab = kmeans(unit_rows(U), G, seed)[0]
    invs = []
    for p in perms:
        inv = np.empty(SIZE * SIZE, dtype=int)
        inv[p] = np.arange(SIZE * SIZE)
        invs.append(inv)

    def assign(Z):
        V = np.zeros((len(Z), G))
        for i in range(MAPS):
            a = dist(Z, Ws[i]).argmin(1)
            g = lab[invs[i][a]]
            np.add.at(V, (np.arange(len(Z)), g), 1)
        return V.argmax(1)
    return assign(Ztr), assign(Zte)


X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1)

for fi in (0, 1, 2):
    te = folds[fi]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = ml.standardize(X[tr], X[te])

    t0 = time.time()
    gtr, gte = ml.vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
    tb = time.time() - t0
    ab = hits(gtr, gte, y[tr], y[te]).mean()

    t0 = time.time()
    gtr2, gte2 = consensus(Ztr, Zte, 1)
    tc = time.time() - t0
    ac = hits(gtr2, gte2, y[tr], y[te]).mean()

    print(f"fold {fi}: best acc {ab:.3f} ({tb:.1f}s) | consensus acc {ac:.3f} ({tc:.1f}s) "
          f"| consensus train-group sizes {np.bincount(gtr2, minlength=7)}")
```

```
script: scripts/step01.py
exit code: 0   time: 11.53 s
--- stdout ---
som_core lib available: True
fold 0: best acc 0.938 (1.9s) | consensus acc 0.938 (1.8s) | consensus train-group sizes [44 56 62 79 54 49 40]
fold 1: best acc 0.938 (1.9s) | consensus acc 0.917 (1.8s) | consensus train-group sizes [48 53 36 50 76 53 68]
fold 2: best acc 0.958 (2.0s) | consensus acc 0.896 (2.0s) | consensus train-group sizes [38 80 71 29 56 64 46]

```

## run_python Compare best vs consensus over 9 folds (3 seeds x 3 folds) on autocorr

```python
import time
import numpy as np
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, hits

MAPS, SIZE, PASSES = 30, 8, 100
G = ml.GROUPS


def match_perm(Wm, W0):
    D = np.ascontiguousarray(dist(Wm, W0, True).T)
    n, m = len(W0), len(Wm)
    perm = np.full(n, -1, dtype=int)
    used = np.zeros(m, bool)
    for idx in np.argsort(D.ravel(), kind='stable'):
        j, i = divmod(int(idx), m)
        if perm[j] == -1 and not used[i]:
            perm[j] = i
            used[i] = True
            if np.all(perm >= 0):
                break
    return perm


def consensus(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Ws = [train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES) for i in range(MAPS)]
    Cbar = np.zeros((SIZE * SIZE, SIZE * SIZE))
    perms = []
    for i in range(MAPS):
        C = links(Ztr, Ws[i])
        p = np.arange(SIZE * SIZE) if i == 0 else match_perm(Ws[i], Ws[0])
        perms.append(p)
        Cbar += C[np.ix_(p, p)]
    Cbar /= MAPS
    U = top_vectors(Cbar + 1e-9, G)[1]
    lab = kmeans(unit_rows(U), G, seed)[0]
    invs = []
    for p in perms:
        inv = np.empty(SIZE * SIZE, dtype=int)
        inv[p] = np.arange(SIZE * SIZE)
        invs.append(inv)

    def assign(Z):
        V = np.zeros((len(Z), G))
        for i in range(MAPS):
            a = dist(Z, Ws[i]).argmin(1)
            g = lab[invs[i][a]]
            np.add.at(V, (np.arange(len(Z)), g), 1)
        return V.argmax(1)
    return assign(Ztr), assign(Zte)


X, y, child = ml.load("autocorr")
acc_b, acc_c = [], []
t0 = time.time()
for seed in (1, 2, 3):
    for fi in (0, 1, 2):
        te = ml.folds(child, seed)[fi]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        gtr, gte = ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        acc_b.append(hits(gtr, gte, y[tr], y[te]).mean())
        gtr2, gte2 = consensus(Ztr, Zte, seed)
        acc_c.append(hits(gtr2, gte2, y[tr], y[te]).mean())
print("folds:", len(acc_b), "total time %.1fs" % (time.time() - t0))
print("best      mean %.4f  sd %.4f" % (np.mean(acc_b), np.std(acc_b)))
print("consensus mean %.4f  sd %.4f" % (np.mean(acc_c), np.std(acc_c)))
print("per-fold diff (consensus - best):", np.round(np.array(acc_c) - np.array(acc_b), 3))
```

```
script: scripts/step02.py
exit code: 0   time: 33.55 s
--- stdout ---
folds: 9 total time 33.5s
best      mean 0.9167  sd 0.0564
consensus mean 0.8866  sd 0.0742
per-fold diff (consensus - best): [ 0.    -0.021 -0.062  0.    -0.021 -0.021  0.    -0.083 -0.062]

```

## run_python Diagnose: alignment quality, unaligned averaging, per-map spectral voting vs best

```python
import time
import numpy as np
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, hits

MAPS, SIZE, PASSES = 30, 8, 100
G = ml.GROUPS


def match_perm(Wm, W0):
    D = np.ascontiguousarray(dist(Wm, W0, True).T)
    n, m = len(W0), len(Wm)
    perm = np.full(n, -1, dtype=int)
    used = np.zeros(m, bool)
    for idx in np.argsort(D.ravel(), kind='stable'):
        j, i = divmod(int(idx), m)
        if perm[j] == -1 and not used[i]:
            perm[j] = i
            used[i] = True
            if np.all(perm >= 0):
                break
    return perm


def maps_of(Ztr, seed):
    return [train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES) for i in range(MAPS)]


def consensus(Ztr, Zte, seed, mode="aligned"):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Ws = maps_of(Ztr, seed)
    Cbar = np.zeros((SIZE * SIZE, SIZE * SIZE))
    perms = []
    for i in range(MAPS):
        C = links(Ztr, Ws[i])
        if mode == "unaligned":
            p = np.arange(SIZE * SIZE)
        else:
            p = np.arange(SIZE * SIZE) if i == 0 else match_perm(Ws[i], Ws[0])
        perms.append(p)
        Cbar += C[np.ix_(p, p)]
    Cbar /= MAPS
    U = top_vectors(Cbar + 1e-9, G)[1]
    lab = kmeans(unit_rows(U), G, seed)[0]
    invs = []
    for p in perms:
        inv = np.empty(SIZE * SIZE, dtype=int)
        inv[p] = np.arange(SIZE * SIZE)
        invs.append(inv)

    def assign(Z):
        V = np.zeros((len(Z), G))
        for i in range(MAPS):
            a = dist(Z, Ws[i]).argmin(1)
            g = lab[invs[i][a]]
            np.add.at(V, (np.arange(len(Z)), g), 1)
        return V.argmax(1)
    return assign(Ztr), assign(Zte)


def permap_spectral(Ztr, Zte, seed):
    """Node-level consensus WITHOUT graph averaging: each map reads its own links."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Ws = maps_of(Ztr, seed)
    labs = []
    for i in range(MAPS):
        C = links(Ztr, Ws[i]) + 1e-9
        U = top_vectors(C, G)[1]
        labs.append(kmeans(unit_rows(U), G, seed + i)[0])

    def assign(Z):
        V = np.zeros((len(Z), G))
        for i in range(MAPS):
            a = dist(Z, Ws[i]).argmin(1)
            np.add.at(V, (np.arange(len(Z)), labs[i][a]), 1)
        return V.argmax(1)
    return assign(Ztr), assign(Zte)


# alignment quality on one fold
X, y, child = ml.load("autocorr")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Ws = maps_of(Ztr, 1)
ratios = []
for i in range(1, MAPS):
    D = dist(Ws[i], Ws[0], True)
    p = match_perm(Ws[i], Ws[0])
    matched = D[p, np.arange(SIZE * SIZE)].mean()
    rand = D.mean()
    ratios.append(matched / rand)
print("alignment: mean matched-dist / mean-dist = %.3f (range %.2f..%.2f)" % (np.mean(ratios), np.min(ratios), np.max(ratios)))

acc = {"best": [], "aligned": [], "unaligned": [], "permap": []}
t0 = time.time()
for seed in (1, 2):
    for fi in (0, 1, 2):
        te = ml.folds(child, seed)[fi]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        g, h = ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        acc["best"].append(hits(g, h, y[tr], y[te]).mean())
        for name, fn in (("aligned", lambda a, b, s: consensus(a, b, s, "aligned")),
                         ("unaligned", lambda a, b, s: consensus(a, b, s, "unaligned")),
                         ("permap", permap_spectral)):
            g, h = fn(Ztr, Zte, seed)
            acc[name].append(hits(g, h, y[tr], y[te]).mean())
print("time %.1fs" % (time.time() - t0))
for k, v in acc.items():
    print(f"{k:10s} mean {np.mean(v):.4f}")
```

```
script: scripts/step03.py
exit code: 0   time: 47.47 s
--- stdout ---
alignment: mean matched-dist / mean-dist = 0.190 (range 0.15..0.24)
time 45.6s
best       mean 0.9201
aligned    mean 0.8993
unaligned  mean 0.6389
permap     mean 0.7292

```

## score Consensus node-level spectral reading: 30 robust maps, link matrices aligned by prototype matching and averaged, spectral+kmeans gives 7 node groups, rows placed by majority vote of winning-node groups across maps

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows

MAPS, SIZE, PASSES = 30, 8, 100
GROUPS = 7


def _match_perm(Wm, W0):
    """Greedy one-to-one matching: for each map-0 node, the nearest unused map-m prototype."""
    D = np.ascontiguousarray(dist(Wm, W0, True).T)
    n, m = len(W0), len(Wm)
    perm = np.full(n, -1, dtype=int)
    used = np.zeros(m, bool)
    for idx in np.argsort(D.ravel(), kind='stable'):
        j, i = divmod(int(idx), m)
        if perm[j] == -1 and not used[i]:
            perm[j] = i
            used[i] = True
            if np.all(perm >= 0):
                break
    return perm


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Ws = [train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES) for i in range(MAPS)]
    Cbar = np.zeros((SIZE * SIZE, SIZE * SIZE))
    perms = []
    for i in range(MAPS):
        C = links(Ztr, Ws[i])
        p = np.arange(SIZE * SIZE) if i == 0 else _match_perm(Ws[i], Ws[0])
        perms.append(p)
        Cbar += C[np.ix_(p, p)]
    Cbar /= MAPS
    U = top_vectors(Cbar + 1e-9, GROUPS)[1]
    lab = kmeans(unit_rows(U), GROUPS, seed)[0]
    invs = []
    for p in perms:
        inv = np.empty(SIZE * SIZE, dtype=int)
        inv[p] = np.arange(SIZE * SIZE)
        invs.append(inv)

    def assign(Z):
        V = np.zeros((len(Z), GROUPS))
        for i in range(MAPS):
            a = dist(Z, Ws[i]).argmin(1)
            g = lab[invs[i][a]]
            np.add.at(V, (np.arange(len(Z)), g), 1)
        return V.argmax(1)

    return assign(Ztr), assign(Zte)
```

```
mean 0.8755, best so far 0.8944 on the same seeds: -0.0190 (standard error 0.0036; children better / worse: 7 / 37)
  rqa       0.6019  (-0.0359)
  autocorr  0.8866  (-0.0197)
  spectr    0.9745  (-0.0069)
  mix       0.9641  (-0.0139)
  tsfresh   0.9502  (-0.0185)
time 23.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built "Consensus node-level spectral reading": 30 robust 8x8 SOMs (100 passes) on clipped features; each map's 64x64 link matrix aligned to map 0 by greedy one-to-one prototype matching, then averaged; spectral embedding (top_vectors) + kmeans on the averaged node graph gives 7 node groups; every training/test row is placed by a majority vote of its winning node's group across the 30 maps.

Scores: mean 0.8755 vs current best 0.8944 on the same seeds (-0.0190, se 0.0036); worse on all five feature sets (rqa -0.036, autocorr -0.020, spectr -0.007, mix -0.014, tsfresh -0.019); 7 children better / 37 worse. Local checks agreed: on autocorr, 0.887-0.899 vs 0.917-0.920.

Diagnostics: the prototype alignment is meaningful (matched prototypes sit at ~19% of the mean prototype distance), and averaging matters (unaligned averaging collapses to 0.639; per-map spectral node voting without averaging is 0.729) — yet the consensus still loses to row co-association.

Most likely reason (guess): a 64-node consensus graph and a majority vote over winning nodes discard most of the information the 432-row co-association matrix preserves; node groups from a small graph do not separate the 7 tasks as cleanly, and test placement through winning-node votes loses the fine-grained test-to-train similarity that vote_links exploits. The alignment, though meaningful, still adds noise. The idea is clearly worse and was not rescued.
