# Margin-calibrated links

Keep the current clipping and maps=20, size=7, passes=200, but copy the vote_links body and replace only C=links(Ztr,W)+diag(...). For each map compute D=dist(Ztr,W), a=D.argmin(1), and b as the second-best column. Let margin=(D[row,b]-D[row,a])/(D[row,b]+D[row,a]+1e-9). Add margin to C[a,b] and C[b,a] for every row, then add the same diagonal boost 2.0*np.bincount(a). Continue with the same Q normalization, S and T construction.

Why: In weak rqa, a row whose best and second-best nodes are almost tied is an unreliable node measurement. Weighting links by the normalized margin combines votes by precision and should reduce spurious edges that tear crawling apart.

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

## run_python Run margin-calibrated vote_links on rqa seed 1, check timing

```python
import time, numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, standardize, load, folds, hits

def margin_vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200, clip=2.0):
    Ztr, Zte = np.clip(Ztr, -clip, clip), np.clip(Zte, -clip, clip)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        D = dist(Ztr, W)
        two = np.argsort(D, axis=1)[:, :2]
        a, b = two[:, 0], two[:, 1]
        m = (D[two[:, 1], np.arange(len(W)) * 0 + 0] * 0)  # placeholder
        Db = D[np.arange(len(D)), b]
        margin = (Db - D[np.arange(len(D)), a]) / (Db + D[np.arange(len(D)), a] + 1e-9)
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (a, b), margin)
        np.add.at(C, (b, a), margin)
        C = C + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        bT = dist(Zte, W).argmin(1)
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(bT, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("rqa")
t0 = time.time()
accs = []
for te in folds(child, 1, 9):
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    gtr, gte = margin_vote_links(Ztr, Zte, 1)
    accs.append(hits(gtr, gte, y[tr], y[te]).mean())
print("time", time.time()-t0)
print("mean rqa seed1:", np.mean(accs), "groups per fold:", None)
```

```
script: scripts/step01.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/idea_race/qwen4_35b_a3b_thinking/idea_123/scripts/step01.py", line 35, in <module>
    gtr, gte = margin_vote_links(Ztr, Zte, 1)
               ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/idea_race/qwen4_35b_a3b_thinking/idea_123/scripts/step01.py", line 12, in margin_vote_links
    m = (D[two[:, 1], np.arange(len(W)) * 0 + 0] * 0)  # placeholder
         ~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes (384,) (49,) 

```

## run_python Run fixed margin vote_links on rqa seed 1

```python
import time, numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans, GROUPS, standardize, load, folds, hits

def margin_vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200, clip=2.0):
    Ztr, Zte = np.clip(Ztr, -clip, clip), np.clip(Zte, -clip, clip)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        D = dist(Ztr, W)
        two = np.argsort(D, axis=1)[:, :2]
        a, b = two[:, 0], two[:, 1]
        Db = D[np.arange(len(D)), b]
        margin = (Db - D[np.arange(len(D)), a]) / (Db + D[np.arange(len(D)), a] + 1e-9)
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (a, b), margin)
        np.add.at(C, (b, a), margin)
        C = C + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        bT = dist(Zte, W).argmin(1)
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(bT, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("rqa")
t0 = time.time()
accs = []
for te in folds(child, 1, 9):
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    gtr, gte = margin_vote_links(Ztr, Zte, 1)
    accs.append(hits(gtr, gte, y[tr], y[te]).mean())
print("time", round(time.time()-t0,1))
print("mean rqa seed1:", round(np.mean(accs),4))
```

```
script: scripts/step02.py
exit code: 0   time: 2.21 s
--- stdout ---
time 2.1
mean rqa seed1: 0.7986

```

## run_python Baseline vote_links on rqa seed 1 for comparison

```python
import numpy as np
from movement_lab import vote_links, standardize, load, folds, hits

X, y, child = load("rqa")
accs = []
for te in folds(child, 1, 9):
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    gtr, gte = vote_links(np.clip(Ztr,-2,2), np.clip(Zte,-2,2), 1, maps=20, size=7, passes=200)
    accs.append(hits(gtr, gte, y[tr], y[te]).mean())
print("baseline vote_links rqa seed1:", round(np.mean(accs),4))
```

```
script: scripts/step03.py
exit code: 0   time: 2.35 s
--- stdout ---
baseline vote_links rqa seed1: 0.8056

```

## run_python Compare margin vs baseline on autocorr seed 1

```python
import numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans, GROUPS, standardize, load, folds, hits, vote_links

def margin_vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        D = dist(Ztr, W)
        two = np.argsort(D, axis=1)[:, :2]
        a, b = two[:, 0], two[:, 1]
        Da, Db = D[np.arange(len(D)), a], D[np.arange(len(D)), b]
        margin = (Db - Da) / (Db + Da + 1e-9)
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (a, b), margin)
        np.add.at(C, (b, a), margin)
        C = C + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        bT = dist(Zte, W).argmin(1)
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(bT, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

for s in ("autocorr",):
    X, y, child = load(s)
    m_acc, b_acc = [], []
    for te in folds(child, 1, 9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        m_acc.append(hits(*margin_vote_links(Ztr, Zte, 1), y[tr], y[te]).mean())
        b_acc.append(hits(*vote_links(Ztr, Zte, 1, maps=20, size=7, passes=200), y[tr], y[te]).mean())
    print(s, "margin:", round(np.mean(m_acc),4), "baseline:", round(np.mean(b_acc),4))
```

```
script: scripts/step04.py
exit code: 0   time: 4.99 s
--- stdout ---
autocorr margin: 0.9653 baseline: 0.9606

```

## score Margin-calibrated links: off-diagonal links weighted by normalized best/second-best margin instead of raw counts

```python
import numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        D = dist(Ztr, W)
        two = np.argsort(D, axis=1)[:, :2]
        a, b = two[:, 0], two[:, 1]
        Da, Db = D[np.arange(len(D)), a], D[np.arange(len(D)), b]
        margin = (Db - Da) / (Db + Da + 1e-9)
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (a, b), margin)
        np.add.at(C, (b, a), margin)
        C = C + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        bT = dist(Zte, W).argmin(1)
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(bT, a)] / 20
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8845, best so far 0.8872 on the same seeds: -0.0026 (standard error 0.0012; children better / worse: 2 / 8)
  rqa       0.8067  (-0.0041)
  autocorr  0.9624  (-0.0012)
time 1.7 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built margin-calibrated links: kept vote_links (clip ±2, 20 maps, size 7, 200 passes) but replaced the raw off-diagonal link counts with per-row margin-weighted votes, margin = (D_second - D_best)/(D_second + D_best + 1e-9) added to C[a,b] and C[b,a], plus the same diagonal boost 2.0*bincount(a). Tested locally (rqa/autocorr seed 1: -0.007 / +0.005) and with the fixed scorer: mean 0.8845 vs 0.8872 best (rqa 0.8067, -0.0041; autocorr 0.9624, -0.0012; 2/8 children better), i.e. slightly worse. Likely reason: margins are mostly well below 1, so the off-diagonal node-link evidence shrinks by roughly a factor of 2-3 relative to the unchanged diagonal self-votes, weakening the connectivity signal that spectral clustering needs (guess — not tested directly, though the local single-seed pattern of rqa down / autocorr up is consistent with a generally diluted link matrix). Conclusion: the idea does not help; the original unweighted links of vote_links stay best.
