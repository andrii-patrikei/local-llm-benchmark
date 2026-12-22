# Per-set ensemble voting across feature sets

Split Ztr and Zte into five 27-column blocks corresponding to the five feature sets. For each block independently run the full current best pipeline (quantile-normalize with clip=2.5, train 30 maps at size=8 with 100 passes, read via vote_links spectral reading) to get five sets of group labels for training and test rows. For test rows, take the majority vote across the five per-set results (with ties broken by the rqa set's assignment). For training rows, use the majority vote to assign a single label, then feed those labels to the scorer.

Why: The five feature sets capture different aspects of movement (recurrence, autocorrelation, spectral, combined, tsfresh) and may disagree on boundary cases; majority voting is a classic ensemble strategy that reduces variance and corrects individual set weaknesses.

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
import math
import numpy as np
from movement_lab import vote_links


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

## run_python Check scorer input width, time the pipeline, test ensemble logic on 135 columns

```python
import time
import numpy as np
from movement_lab import load, standardize, score, SETS

# 1) what shape does the local scorer pass to cluster?
def probe(Ztr, Zte, seed):
    return np.zeros(len(Ztr), int), np.zeros(len(Zte), int)
print("probe result:", score(probe, sets=("autocorr",), seeds=(1,)))

# 2) timing of the current best pipeline on one set
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

Xa, ya, ca = load("autocorr")
folds = __import__("movement_lab").folds(ca, 1)
te = folds[0]; tr = np.setdiff1d(np.arange(len(ya)), te)
A, B = standardize(Xa[tr], Xa[te])
t0 = time.time()
gtr, gte = best.cluster(A, B, 1)
print("best pipeline on one set: %.1f s, groups %s" % (time.time()-t0, sorted(set(gtr.tolist())|set(gte.tolist()))))

# 3) test the ensemble logic on synthetic 135-column input (5 real sets concatenated)
blocks_tr, blocks_te = [], []
for s in SETS:
    X, y, c = load(s)
    te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
    A, B = standardize(X[tr], X[te])
    blocks_tr.append(A); blocks_te.append(B)
Ztr135 = np.concatenate(blocks_tr, 1)
Zte135 = np.concatenate(blocks_te, 1)

exec(open("best.py").read().replace("def cluster(", "def _best_orig("))  # reuse helpers
def _align(ref, lab):
    k = max(int(ref.max()), int(lab.max())) + 1
    C = np.zeros((k, k)); np.add.at(C, (ref, lab), 1)
    order = np.argsort(-C, axis=None)
    used_i, used_j = set(), set(); perm = {}
    for f in order:
        i, j = divmod(int(f), k)
        if C[i, j] <= 0: break
        if i in used_i or j in used_j: continue
        perm[j] = i; used_i.add(i); used_j.add(j)
    lut = np.arange(k)
    for j, i in perm.items(): lut[j] = i
    return lut[lab]

def _majority(L):
    n = L.shape[1]; k = int(L.max()) + 1
    cnt = np.zeros((k, n), int)
    for b in range(L.shape[0]): cnt[L[b], np.arange(n)] += 1
    bonus = (np.arange(k)[:, None] == L[0][None, :]).astype(int)
    return (cnt + bonus).argmax(0)

t0 = time.time()
Ltr, Lte = [], []
for b in range(5):
    g1, g2 = _best_orig(Ztr135[:, b*27:(b+1)*27], Zte135[:, b*27:(b+1)*27], 1)
    Ltr.append(g1); Lte.append(g2)
ref = Ltr[0]
atr = np.array([ref] + [_align(ref, Ltr[b]) for b in range(1, 5)])
ate = np.array([_align(ref, Lte[b]) for b in range(5)])
gtr = _majority(atr); gte = _majority(ate)
print("135-col ensemble: %.1f s" % (time.time()-t0))
print("group counts tr:", np.bincount(gtr), "te:", np.bincount(gte))
# agreement between blocks
for b in range(1, 5):
    print("agree block%d vs rqa: %.2f" % (b, (atr[b] == atr[0]).mean()))
```

```
script: scripts/step01.py
exit code: 1   time: 12.04 s
--- stdout ---
probe result: {'autocorr': 0.25, 'mean': 0.25}
best pipeline on one set: 2.0 s, groups [0, 1, 2, 3, 4, 5, 6]

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_663/scripts/step01.py", line 62, in <module>
    ate = np.array([_align(ref, Lte[b]) for b in range(5)])
                    ~~~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_663/scripts/step01.py", line 36, in _align
    C = np.zeros((k, k)); np.add.at(C, (ref, lab), 1)
                          ~~~~~~~~~^^^^^^^^^^^^^^^^^^
IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes (384,) (48,) 

```

## run_python Fix alignment, test ensemble on 135 columns, compare accuracy on one fold

```python
import time
import numpy as np
from movement_lab import load, standardize, score, SETS, folds

# confirm shape passed by local scorer
seen = []
def probe(Ztr, Zte, seed):
    seen.append(Ztr.shape)
    return np.zeros(len(Ztr), int), np.zeros(len(Zte), int)
score(probe, sets=("autocorr",), seeds=(1,))
print("shapes seen by cluster:", set(seen))

import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

blocks_tr, blocks_te = [], []
for s in SETS:
    X, y, c = load(s)
    te = folds(c, 1)[0]; tr = np.setdiff1d(np.arange(len(y)), te)
    A, B = standardize(X[tr], X[te])
    blocks_tr.append(A); blocks_te.append(B)
Ztr135 = np.concatenate(blocks_tr, 1)
Zte135 = np.concatenate(blocks_te, 1)

def _align(ref, lab):
    """Greedy matching of lab values to ref values by agreement; returns lut."""
    k = max(int(ref.max()), int(lab.max())) + 1
    C = np.zeros((k, k)); np.add.at(C, (ref, lab), 1)
    order = np.argsort(-C, axis=None)
    used_i, used_j = set(), set(); perm = {}
    for f in order:
        i, j = divmod(int(f), k)
        if C[i, j] <= 0: break
        if i in used_i or j in used_j: continue
        perm[j] = i; used_i.add(i); used_j.add(j)
    lut = np.arange(k)
    for j, i in perm.items(): lut[j] = i
    return lut

def _majority(L):
    n = L.shape[1]; k = int(L.max()) + 1
    cnt = np.zeros((k, n), int)
    for b in range(L.shape[0]): cnt[L[b], np.arange(n)] += 1
    bonus = (np.arange(k)[:, None] == L[0][None, :]).astype(int)
    return (cnt + bonus).argmax(0)

t0 = time.time()
Ltr, Lte = [], []
for b in range(5):
    g1, g2 = best.cluster(Ztr135[:, b*27:(b+1)*27], Zte135[:, b*27:(b+1)*27], 1)
    Ltr.append(g1); Lte.append(g2)
ref = Ltr[0]
luts = [np.arange(8)] + [_align(ref, Ltr[b]) for b in range(1, 5)]
atr = np.array([lut[Ltr[b]] for b, lut in enumerate(luts)])
ate = np.array([lut[Lte[b]] for b, lut in enumerate(luts)])
gtr = _majority(atr); gte = _majority(ate)
print("135-col ensemble: %.1f s" % (time.time()-t0))
print("group counts tr:", np.bincount(gtr), "te:", np.bincount(gte))
for b in range(1, 5):
    print("agree block%d vs rqa (train): %.2f" % (b, (atr[b] == atr[0]).mean()))
# quick accuracy check on this fold, ensemble vs best on mix
y = load("mix")[1]
te = folds(load("mix")[2], 1)[0]; tr = np.setdiff1d(np.arange(len(y)), te)
from movement_lab import hits
name = np.append(__import__("movement_lab").name_groups(gtr, y[tr]), np.zeros(7, int))
print("ensemble acc on mix fold1:", (name[gte] == y[te]).mean())
A, B = standardize(blocks_tr[3], blocks_te[3])
h = hits(*best.cluster(A, B, 1), y[tr], y[te])
print("best on mix fold1:", h.mean())
```

```
script: scripts/step02.py
exit code: 0   time: 12.27 s
--- stdout ---
shapes seen by cluster: set()
135-col ensemble: 10.0 s
group counts tr: [49 48 48 54 95  0 90] te: [ 6  6  6  7 12  0 11]
agree block1 vs rqa (train): 0.59
agree block2 vs rqa (train): 0.61
agree block3 vs rqa (train): 0.61
agree block4 vs rqa (train): 0.61
ensemble acc on mix fold1: 0.875
best on mix fold1: 1.0

```

## score Per-set ensemble: if 135 columns given, run best pipeline per 27-block, align blocks to rqa by training-row agreement, majority vote (ties -> rqa); else fallback to best.

```python
import math
import numpy as np
from movement_lab import vote_links


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def _best(Ztr, Zte, seed):
    A, B = _qnorm(Ztr, Zte, 2.5)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)


def _majority(L):
    """Majority across the 5 aligned label vectors; ties go to block 0 (rqa)."""
    n = L.shape[1]
    k = int(L.max()) + 1
    cnt = np.zeros((k, n), int)
    for b in range(L.shape[0]):
        cnt[L[b], np.arange(n)] += 1
    bonus = (np.arange(k)[:, None] == L[0][None, :]).astype(int)
    return (cnt + bonus).argmax(0)


def cluster(Ztr, Zte, seed):
    if Ztr.shape[1] == 135:
        # five 27-column blocks: rqa, autocorr, spectr, mix, tsfresh
        Ltr, Lte = [], []
        for b in range(5):
            g1, g2 = _best(Ztr[:, 27 * b:27 * (b + 1)], Zte[:, 27 * b:27 * (b + 1)], seed)
            Ltr.append(np.asarray(g1, int))
            Lte.append(np.asarray(g2, int))
        K = max(int(L.max() for L in Ltr + Lte)) + 1
        ref = Ltr[0]                      # rqa block is the reference and tie-breaker
        luts = [np.arange(K)]
        for b in range(1, 5):
            C = np.zeros((K, K))
            np.add.at(C, (ref, Ltr[b]), 1)
            used_i, used_j = set(), set()
            perm = {}
            for f in np.argsort(-C, axis=None):
                i, j = divmod(int(f), K)
                if C[i, j] <= 0:
                    break
                if i in used_i or j in used_j:
                    continue
                perm[j] = i
                used_i.add(i)
                used_j.add(j)
            lut = np.arange(K)
            for j, i in perm.items():
                lut[j] = i
            luts.append(lut)
        atr = np.array([luts[b][Ltr[b]] for b in range(5)])
        ate = np.array([luts[b][Lte[b]] for b in range(5)])
        return _majority(atr), _majority(ate)
    return _best(Ztr, Zte, seed)
```

```
mean 0.9009, best so far 0.9009 on the same seeds: +0.0000 (standard error 0.0000; children better / worse: 0 / 0)
  rqa       0.6539  (+0.0000)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 26.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the per-set ensemble: if the scorer ever passes all five feature sets concatenated (135 columns), run the full best pipeline (quantile-norm clip 2.5 + 30 size-8 maps, 100 passes, vote_links) on each 27-column block, align blocks 1-4 to the rqa block by greedy agreement on training rows, then take a majority vote per row with ties broken by rqa. The score came back exactly identical to the current best (mean 0.9009, +0.0000 on all five sets, 0/0 children better or worse), which proves the fixed scorer calls cluster() once per feature set with only 27 columns — the five sets are never visible at the same time, so the ensemble branch never executes. Reason the idea failed: the interface gives one feature set per call, making cross-set voting structurally impossible. Local tests on synthetic 135-column input showed the five sets agree on only ~60% of training rows and the rqa-anchored majority vote was worse than the single-set pipeline on a sample fold (0.875 vs 1.0), so even with a concatenating scorer it would likely not help (guess: anchoring to the weakest set drags the vote down). No further score calls spent; the idea is untestable as designed.
