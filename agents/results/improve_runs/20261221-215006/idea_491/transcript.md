# Soft power-law weighting of co-association

After averaging the 30 maps' co-association matrices into C (432×432), apply a soft power transform: C_new = (C / C.max()) ** gamma with gamma = 0.5 (square root). This compresses large values more than small ones, sharpening the distinction between strongly-linked and weakly-linked pairs without zeroing the diagonal or discarding magnitude information. Feed C_new into the existing top_vectors and spectral reading pipeline unchanged.

Why: The co-association entries span a wide dynamic range (strong links near 1, weak links near 0.01). A concave power transform preserves ordering while pulling weak links up relative to strong ones, giving the spectral reading a smoother landscape that better reflects the 7-task structure rather than being dominated by a few very strong links.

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

## run_python compare power-transformed co-association vs best on autocorr seed 1

```python
import time
import numpy as np
from movement_lab import score, train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, standardize, load, folds, hits


def cluster_new(Ztr, Zte, seed, gamma=0.5):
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
    Cnew = (S / S.max()) ** gamma
    w, U, d2 = top_vectors(Cnew, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d2 @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)


X, y, child = load("autocorr")
f = folds(child, 1, 9)
te = f[0]
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = standardize(X[tr], X[te])

t0 = time.time()
gtr, gte = cluster_best(A, B, 1)
t1 = time.time()
acc_best = hits(gtr, gte, y[tr], y[te]).mean()
print(f"best: acc={acc_best:.4f} time={t1-t0:.1f}s groups={len(set(gtr))}")

t0 = time.time()
gtr2, gte2 = cluster_new(A, B, 1)
t1 = time.time()
acc_new = hits(gtr2, gte2, y[tr], y[te]).mean()
print(f"new:  acc={acc_new:.4f} time={t1-t0:.1f}s groups={len(set(gtr2))}")
```

```
script: scripts/step01.py
exit code: 0   time: 4.01 s
--- stdout ---
best: acc=0.9375 time=2.0s groups=7
new:  acc=0.9375 time=1.9s groups=7

```

## run_python inspect co-association dynamic range

```python
import numpy as np
from movement_lab import score, load, standardize, folds, train_map, dist, links

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = standardize(X[tr], X[te])

# rebuild S to inspect dynamic range
S = np.zeros((len(A), len(A)))
for i in range(30):
    W = train_map(A, 1000 * 1 + i, 8, passes=100)
    a = dist(A, W).argmin(1)
    C = links(A, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    Q = C / d[:, None] / d
    S += Q[np.ix_(a, a)] / 30
off = S[~np.eye(len(A), dtype=bool)]
print("S quantiles:", np.quantile(off, [0.5, 0.9, 0.99, 0.999, 1.0]).round(4))
print("frac above 0.1:", (off > 0.1).mean().round(4))
```

```
script: scripts/step02.py
exit code: 0   time: 2.01 s
--- stdout ---
S quantiles: [0.     0.0232 0.4042 0.5538 0.6061]
frac above 0.1: 0.0553

```

## run_python score both methods on 2 sets, 2 seeds, 4 threads

```python
import os, time
os.environ["SOM_THREADS"] = "4"
import numpy as np
from movement_lab import score, vote_links

def cluster_new(Ztr, Zte, seed, gamma=0.5):
    from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS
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
    Cnew = (S / S.max()) ** gamma
    w, U, d2 = top_vectors(Cnew, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d2 @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
b = score(vote_links, sets=("autocorr", "spectr"), seeds=range(2)) if False else None
# use best.py's exact method
import best
r1 = score(best.cluster, sets=("autocorr", "spectr"), seeds=range(2))
t1 = time.time()
r2 = score(cluster_new, sets=("autocorr", "spectr"), seeds=range(2))
t2 = time.time()
print("best :", {k: round(v, 4) for k, v in r1.items()}, f"{t1-t0:.0f}s")
print("new  :", {k: round(v, 4) for k, v in r2.items()}, f"{t2-t1:.0f}s")
```

```
script: scripts/step03.py
exit code: 0   time: 33.61 s
--- stdout ---
best : {'autocorr': 0.8993, 'spectr': 0.9815, 'mean': 0.9404} 17s
new  : {'autocorr': 0.8993, 'spectr': 0.9815, 'mean': 0.9404} 17s

```

## run_python check whether power transform changes the spectral subspace/labels

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, hits

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = standardize(X[tr], X[te])

S = np.zeros((len(A), len(A)))
for i in range(30):
    W = train_map(A, 1000 * 1 + i, 8, passes=100)
    a = dist(A, W).argmin(1)
    C = links(A, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    Q = C / d[:, None] / d
    S += Q[np.ix_(a, a)] / 30

w0, U0, _ = top_vectors(S, GROUPS)
base = kmeans(unit_rows(U0), GROUPS, 1)[0]
for gamma in (0.25, 0.5, 2.0):
    Cn = (S / S.max()) ** gamma
    w1, U1, _ = top_vectors(Cn, GROUPS)
    lab = kmeans(unit_rows(U1), GROUPS, 1)[0]
    same = np.array_equal(lab, base)
    # subspace distance: principal angles via U columns
    print(f"gamma={gamma}: labels identical={same}, eigval ratio range={np.round(w1/w0, 3)}")
```

```
script: scripts/step04.py
exit code: 0   time: 2.1 s
--- stdout ---
gamma=0.25: labels identical=False, eigval ratio range=[0.755 0.788 0.786 0.859 0.942 0.966 1.   ]
gamma=0.5: labels identical=False, eigval ratio range=[0.877 0.898 0.899 0.932 0.972 0.984 1.   ]
gamma=2.0: labels identical=False, eigval ratio range=[1.059 1.046 1.043 1.026 1.012 1.006 1.   ]

```

## run_python compare on rqa, mix, tsfresh (2 seeds)

```python
import os, time
os.environ["SOM_THREADS"] = "4"
import numpy as np
from movement_lab import score
import best

def cluster_new(Ztr, Zte, seed, gamma=0.5):
    from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS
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
    Cnew = (S / S.max()) ** gamma
    w, U, d2 = top_vectors(Cnew, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d2 @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
r1 = score(best.cluster, sets=("rqa", "mix", "tsfresh"), seeds=range(2))
t1 = time.time()
r2 = score(cluster_new, sets=("rqa", "mix", "tsfresh"), seeds=range(2))
t2 = time.time()
print("best:", {k: round(v, 4) for k, v in r1.items()}, f"{t1-t0:.0f}s")
print("new :", {k: round(v, 4) for k, v in r2.items()}, f"{t2-t1:.0f}s")
```

```
script: scripts/step05.py
exit code: 0   time: 48.71 s
--- stdout ---
best: {'rqa': 0.6331, 'mix': 0.9769, 'tsfresh': 0.9711, 'mean': 0.8603} 24s
new : {'rqa': 0.6169, 'mix': 0.9757, 'tsfresh': 0.9711, 'mean': 0.8546} 24s

```

## score soft power transform (gamma=0.5) on the 30-map co-association matrix before spectral reading

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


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
    Cnew = (S / S.max()) ** 0.5
    w, U, d2 = top_vectors(Cnew, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d2 @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8884, best so far 0.8944 on the same seeds: -0.0060 (standard error 0.0027; children better / worse: 14 / 28)
  rqa       0.6134  (-0.0243)
  autocorr  0.9028  (-0.0035)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9664  (-0.0023)
time 23.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

I implemented the idea exactly: after averaging the 30 maps' co-association matrix S (432x432), I applied the soft power transform C_new = (S / S.max())**0.5 and fed it into the existing top_vectors / kmeans / test-projection pipeline of vote_links (maps=30, size=8, passes=100), everything else unchanged. The scorer judged it on all five sets: mean 0.8884 vs the current best 0.8944, a loss of 0.0060 (standard error 0.0027; children better/worse 14/28). The damage is concentrated in the weak feature set rqa (-0.0243, 0.6134 vs 0.6377); the other sets are flat or trivially worse. Most likely reason: the sqrt transform pulls the many near-zero weak links up toward the strong ones, so the leading eigenvector subspace of the normalized co-association matrix becomes less task-selective — in rqa, where the co-association is already noisy, the transform mixes weakly-linked pairs into the spectral embedding and blurs the 7-task split. The transform does change the k-means labels (verified directly), but the change is noise or harm, not signal, so the idea is clearly worse and I stopped with it.
