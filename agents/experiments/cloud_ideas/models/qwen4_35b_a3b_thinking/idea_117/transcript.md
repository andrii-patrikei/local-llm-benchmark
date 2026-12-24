# Cloud-averaged node votes

Keep np.clip and vote_links with maps=20, size=7, passes=200. Copy the vote_links body, but after each W=train_map(...) make four perturbed prototype sets W_m = W + 0.10*s*rng.standard_normal(W.shape), where s = np.sqrt(np.mean(Ztr.var(0, ddof=1))) and rng = np.random.default_rng(1000*seed+i). For each W_m compute a_m=dist(Ztr,W_m).argmin(1), b_m=dist(Zte,W_m).argmin(1), C_m=links(Ztr,W_m)+np.diag(2.0*np.bincount(a_m, minlength=len(W_m))), Q_m=C_m/np.sqrt(C_m.sum(1, keepdims=True))/np.sqrt(C_m.sum(1)), and accumulate S += Q_m[np.ix_(a_m,a_m)] and T += Q_m[np.ix_(b_m,a_m)] over all 80 clouds, dividing by 80. Then continue exactly as vote_links does with top_vectors(S,7), unit_rows, kmeans and the current test projection.

Why: The final prototype set is one noisy endpoint; averaging the induced votes over a small cloud approximates the mean of the learning path. This should reduce start-dependent splitting of the two crawling modes in the weak rqa set.

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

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

## run_python check the cloud-averaged cluster runs, timing, group count on rqa

```python
import numpy as np
import time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    ntr, nte = len(Ztr), len(Zte)
    S = np.zeros((ntr, ntr))
    T = np.zeros((nte, ntr))
    s = np.sqrt(np.mean(Ztr.var(0, ddof=1)))
    ncloud = 0
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        rng = np.random.default_rng(1000 * seed + i)
        for _ in range(4):
            Wm = W + 0.10 * s * rng.standard_normal(W.shape)
            a_m = dist(Ztr, Wm).argmin(1)
            b_m = dist(Zte, Wm).argmin(1)
            C_m = links(Ztr, Wm) + np.diag(2.0 * np.bincount(a_m, minlength=len(Wm)))
            d = np.sqrt(np.maximum(C_m.sum(1), 1e-12))
            Q_m = C_m / d[:, None] / d
            S += Q_m[np.ix_(a_m, a_m)]
            T += Q_m[np.ix_(b_m, a_m)]
            ncloud += 1
    S /= ncloud
    T /= ncloud
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# quick determinism + group count check
from movement_lab import load, standardize, folds, hits
X, y, child = load("rqa")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0=time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0)
print("groups tr", sorted(set(gtr.tolist())), "n", len(gtr))
print("groups te", sorted(set(gte.tolist())), "n", len(gte))
print("hits", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 0.65 s
--- stdout ---
time 0.5750598907470703
groups tr [0, 1, 2, 3, 4, 5, 6] n 384
groups te [0, 1, 2, 3, 4, 5, 6] n 48
hits 0.8125

```

## run_python compare cloud-averaged vs current best on rqa, 3 seeds

```python
import numpy as np
from movement_lab import score, vote_links

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    ntr, nte = len(Ztr), len(Zte)
    S = np.zeros((ntr, ntr)); T = np.zeros((nte, ntr))
    s = np.sqrt(np.mean(Ztr.var(0, ddof=1)))
    ncloud = 0
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        rng = np.random.default_rng(1000 * seed + i)
        for _ in range(4):
            Wm = W + 0.10 * s * rng.standard_normal(W.shape)
            a_m = dist(Ztr, Wm).argmin(1); b_m = dist(Zte, Wm).argmin(1)
            C_m = links(Ztr, Wm) + np.diag(2.0 * np.bincount(a_m, minlength=len(Wm)))
            d = np.sqrt(np.maximum(C_m.sum(1), 1e-12)); Q_m = C_m / d[:, None] / d
            S += Q_m[np.ix_(a_m, a_m)]; T += Q_m[np.ix_(b_m, a_m)]; ncloud += 1
    S /= ncloud; T /= ncloud
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import movement_lab as ml
ml.train_map = __import__("movement_lab").train_map
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

best = lambda Ztr, Zte, seed: vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
print("best rqa seeds 0-2:", score(best, sets=("rqa",), seeds=range(3)))
print("cloud rqa seeds 0-2:", score(cluster, sets=("rqa",), seeds=range(3)))
```

```
script: scripts/step02.py
exit code: 0   time: 8.84 s
--- stdout ---
best rqa seeds 0-2: {'rqa': 0.8001543209876543, 'mean': 0.8001543209876543}
cloud rqa seeds 0-2: {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}

```

## run_python compare cloud-averaged vs best on autocorr, 3 seeds

```python
import numpy as np
from movement_lab import score, vote_links
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    ntr, nte = len(Ztr), len(Zte)
    S = np.zeros((ntr, ntr)); T = np.zeros((nte, ntr))
    s = np.sqrt(np.mean(Ztr.var(0, ddof=1)))
    ncloud = 0
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        rng = np.random.default_rng(1000 * seed + i)
        for _ in range(4):
            Wm = W + 0.10 * s * rng.standard_normal(W.shape)
            a_m = dist(Ztr, Wm).argmin(1); b_m = dist(Zte, Wm).argmin(1)
            C_m = links(Ztr, Wm) + np.diag(2.0 * np.bincount(a_m, minlength=len(Wm)))
            d = np.sqrt(np.maximum(C_m.sum(1), 1e-12)); Q_m = C_m / d[:, None] / d
            S += Q_m[np.ix_(a_m, a_m)]; T += Q_m[np.ix_(b_m, a_m)]; ncloud += 1
    S /= ncloud; T /= ncloud
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

best = lambda Ztr, Zte, seed: vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
print("best autocorr seeds 0-2:", score(best, sets=("autocorr",), seeds=range(3))["autocorr"])
print("cloud autocorr seeds 0-2:", score(cluster, sets=("autocorr",), seeds=range(3))["autocorr"])
```

```
script: scripts/step03.py
exit code: 0   time: 8.66 s
--- stdout ---
best autocorr seeds 0-2: 0.9637345679012346
cloud autocorr seeds 0-2: 0.9629629629629629

```

## score cloud-averaged node votes: 4 perturbed prototype clouds per map, votes averaged over 80 clouds

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    ntr, nte = len(Ztr), len(Zte)
    S = np.zeros((ntr, ntr))
    T = np.zeros((nte, ntr))
    s = np.sqrt(np.mean(Ztr.var(0, ddof=1)))
    ncloud = 0
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        rng = np.random.default_rng(1000 * seed + i)
        for _ in range(4):
            Wm = W + 0.10 * s * rng.standard_normal(W.shape)
            a_m = dist(Ztr, Wm).argmin(1)
            b_m = dist(Zte, Wm).argmin(1)
            C_m = links(Ztr, Wm) + np.diag(2.0 * np.bincount(a_m, minlength=len(Wm)))
            d = np.sqrt(np.maximum(C_m.sum(1), 1e-12))
            Q_m = C_m / d[:, None] / d
            S += Q_m[np.ix_(a_m, a_m)]
            T += Q_m[np.ix_(b_m, a_m)]
            ncloud += 1
    S /= ncloud
    T /= ncloud
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8872, best so far 0.8872 on the same seeds: +0.0000 (standard error 0.0012; children better / worse: 5 / 5)
  rqa       0.8096  (-0.0012)
  autocorr  0.9647  (+0.0012)
time 5.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built "cloud-averaged node votes": kept np.clip and vote_links(maps=20, size=7, passes=200), but after each train_map made 4 perturbed prototype sets W_m = W + 0.10*s*randn (s = sqrt(mean feature variance), rng = default_rng(1000*seed+i)), recomputed a_m/b_m, links-based C_m and Q_m, and accumulated the induced votes S and T over all 80 clouds, then read groups exactly as vote_links (top_vectors, unit_rows, kmeans, test projection).

Scores (fixed scorer, same seeds): mean 0.8872, +0.0000 vs the current best; rqa −0.0012, autocorr +0.0012; 5 children better / 5 worse. It is a wash — no improvement.

Likely reason: averaging the votes over a small Gaussian cloud of prototypes mainly smooths the connectivity matrix, but the bottleneck in the weak rqa set is not start-dependent node splitting that this smoothing can fix; the perturbation is small relative to the prototype spread and the underlying links structure already dominates. (guess: the crawling-mode split is a genuine feature ambiguity, not a map-init artifact, so noise-averaged votes cannot resolve it.) Per the instructions I did not rescue it with further tweaks.
