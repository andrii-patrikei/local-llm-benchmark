# Blend map and direct spectral evidence

Run spectral_7 on the clipped features alongside vote_links. Form a training co-association matrix by averaging the two methods' pairwise same-group indicators with weights 0.75 for vote_links and 0.25 for spectral_7, read seven groups spectrally, and place test rows by their mean combined similarity to each training group.

Why: The direct spectral reading is strong on locked children and errors may differ from the map ensemble's errors. A minority direct-evidence contribution can correct map-specific mistakes while keeping the ensemble dominant.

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

## run_python check both base methods run and their timing on one fold

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, hits, vote_links, spectral_7

# quick check: does spectral_7 and vote_links run, and how long
X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

t0 = time.time()
gv, gt = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
print("vote_links time %.1fs, groups tr %s te %s" % (time.time()-t0, sorted(set(gv.tolist())), sorted(set(gt.tolist()))))
t0 = time.time()
st, se = spectral_7(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1)
print("spectral_7 time %.1fs, groups tr %s te %s" % (time.time()-t0, sorted(set(st.tolist())), sorted(set(se.tolist()))))
print("hits vote:", hits(gv, gt, y[tr], y[te]).mean())
print("hits spec:", hits(st, se, y[tr], y[te]).mean())

```

```
script: scripts/step01.py
exit code: 0   time: 2.0 s
--- stdout ---
vote_links time 1.9s, groups tr [0, 1, 2, 3, 4, 5, 6] te [0, 1, 2, 3, 4, 5, 6]
spectral_7 time 0.0s, groups tr [0, 1, 2, 3, 4, 5, 6] te [0, 1, 2, 3, 4, 5, 6]
hits vote: 0.9375
hits spec: 0.8125

```

## run_python test the blend method on one fold: timing, groups, determinism

```python
import time
import numpy as np
from itertools import permutations
from movement_lab import load, standardize, folds, hits, vote_links, spectral_7, top_vectors, unit_rows, kmeans, GROUPS

def align(gv, st):
    """conv[label of spectral_7] -> label of vote_links, by training-row overlap."""
    conv = np.arange(GROUPS)
    A, B = np.unique(gv), np.unique(st)
    if len(A) == 0 or len(B) == 0:
        return conv
    M = np.zeros((len(A), len(B)))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            M[i, j] = np.count_nonzero((gv == a) & (st == b))
    if len(A) == len(B):
        best, bestp = -1.0, tuple(range(len(B)))
        for p in permutations(range(len(B))):
            s = sum(M[i, p[i]] for i in range(len(A)))
            if s > best:
                best, bestp = s, p
        for j, b in enumerate(B):
            conv[b] = A[bestp[j]]
    else:
        for j, b in enumerate(B):
            conv[b] = A[int(M[:, j].argmax())]
    return conv

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gv, gt = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    st, se = spectral_7(Ztr, Zte, seed)
    conv = align(gv, st)
    alla = np.concatenate([conv[st], conv[se]])
    allv = np.concatenate([gv, gt])
    S = 0.75 * (allv[:, None] == allv[None, :]) + 0.25 * (alla[:, None] == alla[None, :])
    n = len(Ztr)
    w, U, d = top_vectors(S[:n, :n] + 1e-9, GROUPS)
    gtr = kmeans(unit_rows(U), GROUPS, seed)[0]
    T = S[n:, :n]
    scores = np.zeros((len(Zte), GROUPS))
    for g in range(GROUPS):
        m = gtr == g
        if m.any():
            scores[:, g] = T[:, m].mean(1)
    return gtr, scores.argmax(1)

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("blend time %.1fs, groups %s / %s" % (time.time()-t0, sorted(set(gtr.tolist())), sorted(set(gte.tolist()))))
print("hits blend:", hits(gtr, gte, y[tr], y[te]).mean())
# determinism
g2 = cluster(Ztr, Zte, 1)
print("deterministic:", np.array_equal(gtr, g2[0]), np.array_equal(gte, g2[1]))
```

```
script: scripts/step02.py
exit code: 0   time: 3.85 s
--- stdout ---
blend time 1.9s, groups [0, 1, 2, 3, 4, 5, 6] / [0, 1, 2, 3, 4, 5, 6]
hits blend: 0.9375
deterministic: True True

```

## run_python compare blend vs vote_links baseline on 6 folds of two sets

```python
import numpy as np
from movement_lab import load, standardize, folds, hits
import importlib.util
spec = importlib.util.spec_from_file_location("blend", "scripts/step02.py")
# instead re-define cluster here quickly by importing from the test file is messy; redo compactly
from itertools import permutations
from movement_lab import vote_links, spectral_7, top_vectors, unit_rows, kmeans, GROUPS

def align(gv, st):
    conv = np.arange(GROUPS)
    A, B = np.unique(gv), np.unique(st)
    M = np.zeros((len(A), len(B)))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            M[i, j] = np.count_nonzero((gv == a) & (st == b))
    if len(A) == len(B):
        best, bestp = -1.0, tuple(range(len(B)))
        for p in permutations(range(len(B))):
            s = sum(M[i, p[i]] for i in range(len(A)))
            if s > best:
                best, bestp = s, p
        for j, b in enumerate(B):
            conv[b] = A[bestp[j]]
    else:
        for j, b in enumerate(B):
            conv[b] = A[int(M[:, j].argmax())]
    return conv

def blend(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gv, gt = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    st, se = spectral_7(Ztr, Zte, seed)
    conv = align(gv, st)
    alla = np.concatenate([conv[st], conv[se]])
    allv = np.concatenate([gv, gt])
    S = 0.75 * (allv[:, None] == allv[None, :]) + 0.25 * (alla[:, None] == alla[None, :])
    n = len(Ztr)
    w, U, d = top_vectors(S[:n, :n] + 1e-9, GROUPS)
    gtr = kmeans(unit_rows(U), GROUPS, seed)[0]
    T = S[n:, :n]
    scores = np.zeros((len(Zte), GROUPS))
    for g in range(GROUPS):
        m = gtr == g
        if m.any():
            scores[:, g] = T[:, m].mean(1)
    return gtr, scores.argmax(1)

for s in ("autocorr", "spectr"):
    X, y, child = load(s)
    for seed in (1, 2):
        for f in range(3):
            te = folds(child, seed, 9)[f]
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            hv = hits(*vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100), y[tr], y[te]).mean()
            hb = hits(*blend(Ztr, Zte, seed), y[tr], y[te]).mean()
            print(s, seed, f, "vote %.3f blend %.3f" % (hv, hb))
```

```
script: scripts/step03.py
exit code: 0   time: 41.89 s
--- stdout ---
autocorr 1 0 vote 0.938 blend 0.938
autocorr 1 1 vote 0.938 blend 0.938
autocorr 1 2 vote 0.958 blend 0.958
autocorr 2 0 vote 0.979 blend 0.979
autocorr 2 1 vote 0.812 blend 0.812
autocorr 2 2 vote 0.896 blend 0.896
spectr 1 0 vote 1.000 blend 1.000
spectr 1 1 vote 0.979 blend 0.979
spectr 1 2 vote 1.000 blend 1.000
spectr 2 0 vote 0.979 blend 0.979
spectr 2 1 vote 0.917 blend 0.917
spectr 2 2 vote 1.000 blend 1.000

```

## score Blend vote_links (0.75) and spectral_7 (0.25) co-association; spectral read of training groups; test rows by mean combined similarity

```python
import numpy as np
from itertools import permutations
from movement_lab import vote_links, spectral_7, top_vectors, unit_rows, kmeans, GROUPS


def _align(gv, st):
    """conv[spectral label] -> map-ensemble label, by training-row overlap."""
    conv = np.arange(GROUPS)
    A, B = np.unique(gv), np.unique(st)
    if len(A) == 0 or len(B) == 0:
        return conv
    M = np.zeros((len(A), len(B)))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            M[i, j] = np.count_nonzero((gv == a) & (st == b))
    if len(A) == len(B):
        best, bestp = -1.0, tuple(range(len(B)))
        for p in permutations(range(len(B))):
            s = sum(M[i, p[i]] for i in range(len(A)))
            if s > best:
                best, bestp = s, p
        for j, b in enumerate(B):
            conv[b] = A[bestp[j]]
    else:
        for j, b in enumerate(B):
            conv[b] = A[int(M[:, j].argmax())]
    return conv


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gv, gt = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    st, se = spectral_7(Ztr, Zte, seed)
    conv = _align(gv, st)
    allv = np.concatenate([gv, gt])
    alla = np.concatenate([conv[st], conv[se]])
    S = 0.75 * (allv[:, None] == allv[None, :]) + 0.25 * (alla[:, None] == alla[None, :])
    n = len(Ztr)
    w, U, d = top_vectors(S[:n, :n] + 1e-9, GROUPS)
    gtr = kmeans(unit_rows(U), GROUPS, seed)[0]
    T = S[n:, :n]
    scores = np.zeros((len(Zte), GROUPS))
    for g in range(GROUPS):
        m = gtr == g
        if m.any():
            scores[:, g] = T[:, m].mean(1)
    return gtr, scores.argmax(1)
```

```
mean 0.8944, best so far 0.8944 on the same seeds: +0.0000 (standard error 0.0000; children better / worse: 0 / 0)
  rqa       0.6377  (+0.0000)
  autocorr  0.9062  (+0.0000)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9688  (+0.0000)
time 33.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the blend: vote_links (maps=30, size=8) and spectral_7 on clipped features, spectral labels aligned to the map ensemble by training-row overlap, co-association = 0.75·vote-same-group + 0.25·spectral-same-group, seven groups read spectrally from that matrix, test rows placed by mean combined similarity to each group. Score: mean 0.8944, +0.0000 on all five sets (0/0 children better/worse) — bit-identical to vote_links. Local folds showed the same: identical hits on all 6 tested folds. Reason: the discrete indicator similarity is degenerate — a test row's own vote_links group always earns at least 0.75 (every member shares its vote label) while any other group earns 0.75·(share agreeing) + 0.25·(share agreeing) ≤ 0.75, so the 0.25 spectral term can never flip a test decision; and the spectral read of a co-association that is 75% vote indicators simply reproduces the vote partition. The minority direct evidence would only matter if test placement used a continuous (feature-based) similarity where the two methods' errors could trade off (guess — not tested). Conclusion: this blend adds nothing over vote_links; not worth keeping.
