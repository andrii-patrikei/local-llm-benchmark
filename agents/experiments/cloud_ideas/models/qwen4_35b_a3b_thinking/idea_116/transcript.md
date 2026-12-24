# Conservative neighbor relabeling

Build S and T exactly as the current clipped vote_links method. Get the initial seven labels from top_vectors(S,7), unit_rows(U) and kmeans. For each training row, take the 12 other rows with the largest S values; for two iterations, count neighbor labels and relabel the row to the label with the largest count, adding +2 to the count of its own current label, with ties going to the own label. After relabeling, recompute each centre as the mean U of that relabeled group; if a group becomes empty, keep its old centre unused, and assign test rows with the existing V projection.

Why: If crawling is sliced into two adjacent lobes, many crawling rows have most of their nearest vote neighbors in the other lobe. The own-label bonus prevents distinct tasks from being merged wholesale, but it can repair the crawling cut.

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

... [10432 characters cut] ...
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
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

## run_python Test conservative neighbor relabeling on rqa seed 1

```python
import time, os
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score

def cluster(Ztr, Zte, seed):
    Ztr = np.clip(Ztr, -2, 2); Zte = np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    n = len(Ztr)
    S = np.zeros((n, n)); T = np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1); b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, 7, seed)
    # canonical order for deterministic ties
    order = np.lexsort(tuple(Ztr.T))
    rank = np.empty(n, int); rank[order] = np.arange(n)
    # top 12 neighbours, tie broken by canonical rank
    neigh = np.empty((n, 12), int)
    for i in range(n):
        cand = np.lexsort((rank, -S[i]))[:12]
        neigh[i] = cand
    labels = lab.copy()
    for _ in range(2):
        counts = np.zeros((n, 7))
        np.add.at(counts, (np.repeat(np.arange(n), 12), labels[neigh.ravel()]), 1)
        rows = np.arange(n)
        counts[rows, labels] += 2.0
        mx = counts.max(1)
        new = np.array([labels[i] if (counts[i] == mx).any() and counts[i, labels[i]] == mx else np.flatnonzero(counts[i] == mx).min() for i in range(n)])
        labels = new
    new_centres = centres.copy(); avail = np.ones(7, bool)
    for j in range(7):
        idx = np.where(labels == j)[0]
        if len(idx): new_centres[j] = Uu[idx].mean(0)
        else: avail[j] = False
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    if avail.all():
        gte = ((V[:, None] - new_centres[None]) ** 2).sum(2).argmin(1)
    else:
        dists = ((V[:, None] - new_centres[None]) ** 2).sum(2)
        dists[:, ~avail] = np.inf
        gte = dists.argmin(1)
    return labels, gte

t=time.time()
try:
    out = score(cluster, sets=("rqa",), seeds=(1,), jobs=4)
    print(out, 'time', time.time()-t)
except Exception as e:
    print('ERR', type(e).__name__, e, 'time', time.time()-t)

```

```
script: scripts/step01.py
exit code: 0   time: 0.91 s
--- stdout ---
ERR ValueError operands could not be broadcast together with shapes (7,) (384,)  time 0.848865270614624

```

## run_python Debug V projection shape

```python
import numpy as np, traceback
T=np.random.rand(5,8); d=np.random.rand(8)+1; U=np.random.rand(8,7); w=np.random.rand(7)+1
try:
    V = T / np.sqrt(np.maximum(T.sum(1),1e-12))[:,None] / d @ U / w
    print('V', V.shape)
except Exception:
    traceback.print_exc()
# explicit
V2 = ((T / np.sqrt(np.maximum(T.sum(1),1e-12))[:,None] / d) @ U) / w
print('V2', V2.shape)
print('precedence', eval("1 / 2 @ np.eye(2) / 3").shape if False else '')

```

```
script: scripts/step02.py
exit code: 0   time: 0.06 s
--- stdout ---
V (5, 7)
V2 (5, 7)
precedence 

```

## run_python Debug candidate on one fold with traceback

```python
import time, traceback
import numpy as np
from movement_lab import load, folds, standardize, train_map, dist, links, top_vectors, unit_rows, kmeans

def cluster(Ztr, Zte, seed):
    Ztr = np.clip(Ztr, -2, 2); Zte = np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    n = len(Ztr)
    S = np.zeros((n, n)); T = np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1); b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    print('maps done', S.shape, T.shape)
    w, U, d = top_vectors(S, 7)
    print('top done', U.shape, d.shape, w.shape)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, 7, seed)
    print('kmeans done', lab.shape, centres.shape)
    order = np.lexsort(tuple(Ztr.T))
    rank = np.empty(n, int); rank[order] = np.arange(n)
    neigh = np.empty((n, 12), int)
    for i in range(n):
        neigh[i] = np.lexsort((rank, -S[i]))[:12]
    print('neigh done')
    labels = lab.copy()
    for it in range(2):
        counts = np.zeros((n, 7))
        rows_rep = np.repeat(np.arange(n), 12)
        cols = labels[neigh.ravel()]
        np.add.at(counts, (rows_rep, cols), 1)
        rows = np.arange(n)
        counts[rows, labels] += 2.0
        mx = counts.max(1)
        new = np.empty(n, int)
        for i in range(n):
            c = counts[i]
            if c[labels[i]] == mx[i]: new[i] = labels[i]
            else: new[i] = np.flatnonzero(c == mx[i]).min()
        labels = new
        print('iter', it, 'changed', (labels != lab).sum())
    new_centres = centres.copy(); avail = np.ones(7, bool)
    for j in range(7):
        idx = np.where(labels == j)[0]
        if len(idx): new_centres[j] = Uu[idx].mean(0)
        else: avail[j] = False
    print('centres', avail)
    denom = np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None]
    V = unit_rows((T / denom / d) @ U / w)
    print('V done', V.shape)
    dists = ((V[:, None] - new_centres[None]) ** 2).sum(2)
    if not avail.all(): dists[:, ~avail] = np.inf
    gte = dists.argmin(1)
    return labels, gte

X,y,ch = load('rqa')
te = folds(ch,1,k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr,Zte = standardize(X[tr], X[te])
print('shapes', Ztr.shape, Zte.shape)
t=time.time()
try:
    gtr,gte = cluster(Ztr,Zte,1)
    print('ok', time.time()-t, np.bincount(gtr), np.bincount(gte))
except Exception:
    traceback.print_exc()

```

```
script: scripts/step03.py
exit code: 0   time: 0.38 s
--- stdout ---
shapes (384, 27) (48, 27)
maps done (384, 384) (48, 384)
top done (384, 7) (384,) (7,)
kmeans done (384,) (7, 7)
neigh done
iter 0 changed 2
iter 1 changed 2
centres [ True  True  True  True  True  True  True]
V done (48, 7)
ok 0.30352258682250977 [48 50 47 64 44 52 79] [6 6 7 9 4 7 9]

```

## run_python Run score on rqa seed 1 with explicit V

```python
import time, traceback
import numpy as np
from movement_lab import score

# reuse candidate by importing previous? redefine minimal with explicit V and tie handling
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans

def cluster(Ztr, Zte, seed):
    Ztr = np.clip(Ztr, -2, 2); Zte = np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    n = len(Ztr)
    S = np.zeros((n, n)); T = np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1); b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, 7, seed)
    order = np.lexsort(tuple(Ztr.T))
    rank = np.empty(n, int); rank[order] = np.arange(n)
    neigh = np.empty((n, 12), int)
    for i in range(n):
        neigh[i] = np.lexsort((rank, -S[i]))[:12]
    labels = lab.copy()
    for _ in range(2):
        counts = np.zeros((n, 7))
        np.add.at(counts, (np.repeat(np.arange(n), 12), labels[neigh.ravel()]), 1)
        rows = np.arange(n)
        counts[rows, labels] += 2.0
        mx = counts.max(1)
        new = np.empty(n, int)
        for i in range(n):
            c = counts[i]
            new[i] = labels[i] if c[labels[i]] == mx[i] else np.flatnonzero(c == mx[i]).min()
        labels = new
    new_centres = centres.copy(); avail = np.ones(7, bool)
    for j in range(7):
        idx = np.where(labels == j)[0]
        if len(idx): new_centres[j] = Uu[idx].mean(0)
        else: avail[j] = False
    V = unit_rows((T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d) @ U / w)
    dists = ((V[:, None] - new_centres[None]) ** 2).sum(2)
    if not avail.all(): dists[:, ~avail] = np.inf
    return labels, dists.argmin(1)

t=time.time()
try:
    out = score(cluster, sets=("rqa",), seeds=(1,), jobs=1)
    print(out, 'time', time.time()-t)
except Exception as e:
    print('ERR', type(e).__name__, e)
    traceback.print_exc()

```

```
script: scripts/step04.py
exit code: 0   time: 2.38 s
--- stdout ---
{'rqa': 0.8032407407407407, 'mean': 0.8032407407407407} time 2.304370880126953

```

## run_python Current best on rqa seed 1 for comparison

```python
import time
import numpy as np
from movement_lab import score, vote_links

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

t=time.time()
out = score(best_cluster, sets=("rqa",), seeds=(1,), jobs=1)
print('best rqa seed1', out, 'time', time.time()-t)

```

```
script: scripts/step05.py
exit code: 0   time: 2.33 s
--- stdout ---
best rqa seed1 {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556} time 2.266338586807251

```

## run_python Compare candidate and best on autocorr seed 1

```python
import time
import numpy as np
from movement_lab import score, vote_links, train_map, dist, links, top_vectors, unit_rows, kmeans

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

def cand_cluster(Ztr, Zte, seed):
    Ztr = np.clip(Ztr, -2, 2); Zte = np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    n = len(Ztr)
    S = np.zeros((n, n)); T = np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1); b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, 7, seed)
    order = np.lexsort(tuple(Ztr.T))
    rank = np.empty(n, int); rank[order] = np.arange(n)
    neigh = np.empty((n, 12), int)
    for i in range(n):
        neigh[i] = np.lexsort((rank, -S[i]))[:12]
    labels = lab.copy()
    for _ in range(2):
        counts = np.zeros((n, 7))
        np.add.at(counts, (np.repeat(np.arange(n), 12), labels[neigh.ravel()]), 1)
        rows = np.arange(n)
        counts[rows, labels] += 2.0
        mx = counts.max(1)
        new = np.empty(n, int)
        for i in range(n):
            c = counts[i]
            new[i] = labels[i] if c[labels[i]] == mx[i] else np.flatnonzero(c == mx[i]).min()
        labels = new
    new_centres = centres.copy(); avail = np.ones(7, bool)
    for j in range(7):
        idx = np.where(labels == j)[0]
        if len(idx): new_centres[j] = Uu[idx].mean(0)
        else: avail[j] = False
    V = unit_rows((T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d) @ U / w)
    dists = ((V[:, None] - new_centres[None]) ** 2).sum(2)
    if not avail.all(): dists[:, ~avail] = np.inf
    return labels, dists.argmin(1)

t=time.time()
b = score(best_cluster, sets=("autocorr",), seeds=(1,), jobs=1)
print('best autocorr', b)
c = score(cand_cluster, sets=("autocorr",), seeds=(1,), jobs=1)
print('cand autocorr', c, 'time', time.time()-t)

```

```
script: scripts/step06.py
exit code: 0   time: 4.92 s
--- stdout ---
best autocorr {'autocorr': 0.9652777777777778, 'mean': 0.9652777777777778}
cand autocorr {'autocorr': 0.9652777777777778, 'mean': 0.9652777777777778} time 4.8454530239105225

```

## run_python Compare synchronous vs canonical sequential relabeling on rqa seed 1

```python
import time
import numpy as np
from movement_lab import score, train_map, dist, links, top_vectors, unit_rows, kmeans

def make_cluster(seq):
    def cluster(Ztr, Zte, seed):
        Ztr = np.clip(Ztr, -2, 2); Zte = np.clip(Zte, -2, 2)
        maps, size, passes = 20, 7, 200
        n = len(Ztr)
        S = np.zeros((n, n)); T = np.zeros((len(Zte), n))
        for i in range(maps):
            W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
            a = dist(Ztr, W).argmin(1); b = dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(b, a)] / maps
        w, U, d = top_vectors(S, 7)
        Uu = unit_rows(U)
        lab, centres = kmeans(Uu, 7, seed)
        order = np.lexsort(tuple(Ztr.T))
        rank = np.empty(n, int); rank[order] = np.arange(n)
        neigh = np.empty((n, 12), int)
        for i in range(n):
            neigh[i] = np.lexsort((rank, -S[i]))[:12]
        labels = lab.copy()
        if seq:
            for _ in range(2):
                for i in order:
                    c = np.bincount(labels[neigh[i]], minlength=7).astype(float)
                    c[labels[i]] += 2.0
                    mx = c.max()
                    if c[labels[i]] == mx: labels[i] = labels[i]
                    else: labels[i] = np.flatnonzero(c == mx).min()
        else:
            for _ in range(2):
                counts = np.zeros((n, 7))
                np.add.at(counts, (np.repeat(np.arange(n), 12), labels[neigh.ravel()]), 1)
                rows = np.arange(n)
                counts[rows, labels] += 2.0
                mx = counts.max(1)
                new = np.empty(n, int)
                for i in range(n):
                    c = counts[i]
                    new[i] = labels[i] if c[labels[i]] == mx[i] else np.flatnonzero(c == mx[i]).min()
                labels = new
        new_centres = centres.copy(); avail = np.ones(7, bool)
        for j in range(7):
            idx = np.where(labels == j)[0]
            if len(idx): new_centres[j] = Uu[idx].mean(0)
            else: avail[j] = False
        V = unit_rows((T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d) @ U / w)
        dists = ((V[:, None] - new_centres[None]) ** 2).sum(2)
        if not avail.all(): dists[:, ~avail] = np.inf
        return labels, dists.argmin(1)
    return cluster

t=time.time()
for name, seq in [('sync',False), ('seq',True)]:
    out = score(make_cluster(seq), sets=("rqa",), seeds=(1,), jobs=1)
    print(name, out, 'time', time.time()-t)

```

```
script: scripts/step07.py
exit code: 0   time: 5.46 s
--- stdout ---
sync {'rqa': 0.8032407407407407, 'mean': 0.8032407407407407} time 2.6749677658081055
seq {'rqa': 0.8032407407407407, 'mean': 0.8032407407407407} time 5.395730495452881

```

## score Conservative neighbor relabeling: two synchronous passes over 12 S-neighbours, own-label +2, recomputed test centres

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    """Clipped 20-map vote_links, then two conservative neighbour relabellings."""
    Ztr = np.clip(Ztr, -2, 2)
    Zte = np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    n = len(Ztr)

    # S and T exactly as in the clipped vote_links method
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    w, U, d = top_vectors(S, 7)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, 7, seed)

    # canonical row order so ties do not depend on the shuffled input order
    order = np.lexsort(tuple(Ztr.T))
    rank = np.empty(n, int)
    rank[order] = np.arange(n)
    neigh = np.empty((n, 12), int)
    for i in range(n):
        neigh[i] = np.lexsort((rank, -S[i]))[:12]

    # two synchronous passes; +2 for the current label, ties go to the current label
    labels = lab.copy()
    rows = np.arange(n)
    for _ in range(2):
        counts = np.zeros((n, 7))
        np.add.at(counts, (np.repeat(rows, 12), labels[neigh.ravel()]), 1)
        counts[rows, labels] += 2.0
        mx = counts.max(1)
        new = np.empty(n, int)
        for i in range(n):
            c = counts[i]
            new[i] = labels[i] if c[labels[i]] == mx[i] else np.flatnonzero(c == mx[i]).min()
        labels = new

    # centres from the relabeled groups; an emptied centre stays unused
    new_centres = centres.copy()
    avail = np.ones(7, bool)
    for j in range(7):
        idx = np.where(labels == j)[0]
        if len(idx):
            new_centres[j] = Uu[idx].mean(0)
        else:
            avail[j] = False

    V = unit_rows((T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d) @ U / w)
    dists = ((V[:, None] - new_centres[None]) ** 2).sum(2)
    if not avail.all():
        dists[:, ~avail] = np.inf
    return labels, dists.argmin(1)
```

```
mean 0.8874, best so far 0.8872 on the same seeds: +0.0003 (standard error 0.0005; children better / worse: 2 / 1)
  rqa       0.8113  (+0.0006)
  autocorr  0.9635  (+0.0000)
time 2.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the conservative neighbor relabeling idea on top of the clipped vote_links method: the same 20 robust 7x7 maps give S and T; initial labels come from top_vectors(S,7), unit_rows and kmeans; then two synchronous passes relabel each training row by the majority label among its 12 largest-S neighbours, with +2 added to its own label and ties going to the own label; test rows use the existing V projection with centres recomputed as the mean U of the relabeled groups, and emptied centres are left unused.

Local checks on rqa seed 1 gave 0.8032 versus 0.8056 for the current best, and autocorr seed 1 was identical at 0.9653. The fixed scorer gave mean 0.8874 versus the best 0.8872 (+0.0003), rqa +0.0006 and autocorr +0.0000. This is below the meaningful difference, so the idea does not win.

Most likely reason: the relabelling is too conservative. In the fold I inspected only a couple of rows changed per pass, meaning the initial spectral/k-means labels already agree with most of the 12-neighbor vote, and the +2 own-label bonus blocks the crawling-lobe repair unless one lobe has a clear majority. Guess: crawling is not split into two adjacent lobes in these feature sets, or vote_links already places the lobes together, so there is little for the relabelling to repair.
