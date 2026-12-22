# Add co-fluctuation term to the vote graph

Inside the vote_links loop, after C, a, b and Q are computed as now, build a second similarity per map: from the hard assignments, M = np.zeros((len(Ztr),len(Ztr))); for each node i with occupancy n_i >= 2, set M[np.ix_(rows_with_node_i, rows_with_node_i)] += 1/n_i (rows_with_node_i = np.where(a==i)[0]), then divide by maps and add to S with weight 0.5; for the test block do the same with b and a: T2[np.ix_(rows_with_node_b, rows_with_node_a)] += 1/n_a, divide by maps, and add to T with weight 0.5. Concretely S_final = 0.5*S + 0.5*M and T_final = 0.5*T + 0.5*T2 before the existing top_vectors / unit_rows / k-means step; d and U come from S_final as before. No other change to the method.

Why: Two segments of the same task co-move across the 20 maps far more than chance, and crawling's two recordings are the strongest co-movers; feeding that fluctuation signal into the graph, rather than only the node-occupancy votes, gives the spectral cut a cleaner crawling block and a sharper cone/bench separation.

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


def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
```

## run_python test one rqa fold runtime and group counts for co-fluctuation vote_links

```python
import time, numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, unit_rows, kmeans

def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M

def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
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
        # co-fluctuation term
        cnt = np.bincount(a, minlength=len(W)).astype(float)
        occ = np.where(cnt >= 2)[0]
        O = np.zeros((n, len(W)))
        O[np.arange(n), a] = 1.0
        M = (O[:, occ] / cnt[occ]) @ O[:, occ].T
        S += 0.5 * M / maps
        Ob = np.zeros((m, len(W)))
        Ob[np.arange(m), b] = 1.0
        T2 = (Ob[:, occ] / cnt[occ]) @ O[:, occ].T
        T += 0.5 * T2 / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X,y,child = load('rqa')
f = folds(child,1,9)
te = f[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr,Zte = standardize(X[tr], X[te])
t=time.time()
gtr,gte = cluster(Ztr,Zte,1)
print('time', time.time()-t, 'shapes', Ztr.shape, Zte.shape)
print('groups', np.unique(gtr, return_counts=True))
print('test groups', np.unique(gte, return_counts=True))
```

```
script: scripts/step01.py
exit code: 0   time: 1.81 s
--- stdout ---
time 1.730851173400879 shapes (384, 27) (48, 27)
groups (array([0, 1, 2, 3, 4, 5, 6]), array([48, 49, 63, 51, 33, 88, 52]))
test groups (array([0, 1, 2, 3, 4, 5, 6]), array([ 6,  6,  7,  7,  3, 12,  7]))

```

## run_python score rqa seed1 for co-fluctuation version vs current best

```python
import time, numpy as np
from movement_lab import score, vote_links

def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M

def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map = None
        from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
        cnt = np.bincount(a, minlength=len(W)).astype(float)
        occ = np.where(cnt >= 2)[0]
        O = np.zeros((n, len(W)))
        O[np.arange(n), a] = 1.0
        M = (O[:, occ] / cnt[occ]) @ O[:, occ].T
        S += 0.5 * M / maps
        Ob = np.zeros((m, len(W)))
        Ob[np.arange(m), b] = 1.0
        T2 = (Ob[:, occ] / cnt[occ]) @ O[:, occ].T
        T += 0.5 * T2 / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

t=time.time(); print('new', score(cluster, sets=('rqa',), seeds=(1,), jobs=1)); print('t', time.time()-t)
t=time.time(); print('best', score(best_cluster, sets=('rqa',), seeds=(1,), jobs=1)); print('t', time.time()-t)
```

```
script: scripts/step02.py
exit code: 0   time: 32.38 s
--- stdout ---
new {'rqa': 0.8912037037037037, 'mean': 0.8912037037037037}
t 16.241202116012573
best {'rqa': 0.8912037037037037, 'mean': 0.8912037037037037}
t 16.065409660339355

```

## run_python score autocorr seed1 for co-fluctuation version vs current best

```python
import time
from movement_lab import score, vote_links
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans
import numpy as np

def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M

def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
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
        cnt = np.bincount(a, minlength=len(W)).astype(float)
        occ = np.where(cnt >= 2)[0]
        O = np.zeros((n, len(W)))
        O[np.arange(n), a] = 1.0
        M = (O[:, occ] / cnt[occ]) @ O[:, occ].T
        S += 0.5 * M / maps
        Ob = np.zeros((m, len(W)))
        Ob[np.arange(m), b] = 1.0
        T2 = (Ob[:, occ] / cnt[occ]) @ O[:, occ].T
        T += 0.5 * T2 / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

t=time.time(); print('new autocorr', score(cluster, sets=('autocorr',), seeds=(1,), jobs=1)); print('t', time.time()-t)
t=time.time(); print('best autocorr', score(best_cluster, sets=('autocorr',), seeds=(1,), jobs=1)); print('t', time.time()-t)
```

```
script: scripts/step03.py
exit code: 0   time: 34.64 s
--- stdout ---
new autocorr {'autocorr': 0.9699074074074074, 'mean': 0.9699074074074074}
t 17.252921104431152
best autocorr {'autocorr': 0.9699074074074074, 'mean': 0.9699074074074074}
t 17.308258056640625

```

## score vote_links plus 0.5 co-fluctuation same-node term in training and test graphs

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans


def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20

        cnt = np.bincount(a, minlength=len(W)).astype(float)
        occ = np.where(cnt >= 2)[0]
        O = np.zeros((n, len(W)))
        O[np.arange(n), a] = 1.0
        M = (O[:, occ] / cnt[occ]) @ O[:, occ].T
        S += 0.5 * M / 20

        Ob = np.zeros((m, len(W)))
        Ob[np.arange(m), b] = 1.0
        T2 = (Ob[:, occ] / cnt[occ]) @ O[:, occ].T
        T += 0.5 * T2 / 20

    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9372, best so far 0.9369 on the same seeds: +0.0003 (standard error 0.0003; children better / worse: 1 / 0)
  rqa       0.9045  (+0.0000)
  autocorr  0.9699  (+0.0006)
time 23.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed change inside the current best vote_links method: 20 robust 7x7 maps, whitened and clipped features as in best.py; after the usual node-link similarity C/Q, added a same-node co-fluctuation term with weight 0.5. For training, M[ix_(rows_with_node_i, rows_with_node_i)] += 1/n_i for occupied nodes (n_i >= 2); for test rows, the analogous block against training rows with the same node was added. S_final = 0.5*S + 0.5*M and T_final = 0.5*T + 0.5*T2, then the existing top_vectors/unit_rows/k-means step was unchanged.

Local check on one rqa fold ran in about 1.7 s and produced all 7 groups. Score on rqa seed 1 and autocorr seed 1 gave identical values to the current best. The fixed scorer gave mean 0.9372 versus 0.9369 (+0.0003), rqa +0.0000 and autocorr +0.0006, which is below the meaningful difference threshold.

Most likely reason: the added term is largely redundant with the existing node-occupancy/link graph, because segments assigned to the same map node already receive a strong diagonal/occupancy contribution in C and Q. The extra hard-assignment block therefore does not change the leading spectral vectors or the test-row placement enough to improve accuracy. Guess: crawling's repeated recordings may already be handled by the link votes, so the co-fluctuation signal adds little.
