# Two-step spectral: embed then re-cluster

After vote_links produces gtr and initial gte, run a second pass: compute 7 cluster centroids in the spectral embedding space (the top-7 eigenvectors, unit-normalized), then reassign every training row to its nearest centroid using Euclidean distance. For test rows, project them into the same 7-dim spectral space (using their co-association row against all 432 training rows, normalized) and assign to the nearest centroid. This refines the boundary between groups after the initial spectral cut.

Why: Spectral clustering via k-means on eigenvectors can produce imbalanced or boundary-shifted groups; a second pass with explicit centroid assignment in the same embedding space can pull ambiguous rows to the correct group without changing the overall structure.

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

## run_python Prototype two-step spectral refinement vs best on autocorr fold, check timing and whether it changes anything

```python
import time
import numpy as np
import movement_lab as ml
import best

print("som_core lib:", ml.som_core.lib())

X, y, child = ml.load("autocorr")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Za, Zb = best._qnorm(Ztr, Zte, 2.5)

t0 = time.time()
gtr, gte = best.cluster(Ztr, Zte, 1)
tbest = time.time() - t0
print("best time %.1fs  groups %d  acc %.3f" % (tbest, len(set(gtr)), ml.hits(gtr, gte, y[tr], y[te])))


def two_step(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = ml.top_vectors(S, 7)
    Uu = ml.unit_rows(U)
    lab, centres = ml.kmeans(Uu, 7, seed)
    # second pass: centroids in embedding space, reassign training rows
    C2 = np.stack([Uu[lab == j].mean(0) if (lab == j).any() else centres[j] for j in range(7)])
    lab2 = ((Uu[:, None] - C2[None]) ** 2).sum(2).argmin(1)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte2 = ((V[:, None] - C2[None]) ** 2).sum(2).argmin(1)
    # variant B: similarity-sum reassignment (consensus), not centroid
    labB = np.empty(len(Ztr), int)
    for i in range(len(Ztr)):
        sc = np.array([S[i, lab == j].sum() for j in range(7)])
        labB[i] = sc.argmax()
    gteB = np.empty(len(Zte), int)
    for i in range(len(Zte)):
        sc = np.array([T[i, lab == j].sum() for j in range(7)])
        gteB[i] = sc.argmax()
    return lab, gte, lab2, gte2, labB, gteB


t0 = time.time()
lab, gte, lab2, gte2, labB, gteB = two_step(Za, Zb, 1)
print("two_step time %.1fs" % (time.time() - t0))
print("literal == best?", np.array_equal(lab2, gtr), np.array_equal(gte2, gte))
print("acc literal-centroid: %.3f" % ml.hits(lab2, gte2, y[tr], y[te]))
print("acc consensus-sum:    %.3f" % ml.hits(labB, gteB, y[tr], y[te]))
print("changed rows literal:", int((lab2 != gtr).sum()), " consensus:", int((labB != gtr).sum()))
```

```
script: scripts/step01.py
exit code: 1   time: 2.05 s
--- stdout ---
som_core lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_660/libsom_core.so', handle 37abbde0 at 0x7622d5aaa270>

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_660/scripts/step01.py", line 17, in <module>
    print("best time %.1fs  groups %d  acc %.3f" % (tbest, len(set(gtr)), ml.hits(gtr, gte, y[tr], y[te])))
          ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
TypeError: only 0-dimensional arrays can be converted to Python scalars

```

## run_python Rerun prototype with fixed prints: timing, whether literal second pass changes anything, consensus variant accuracy

```python
import time
import numpy as np
import movement_lab as ml
import best

X, y, child = ml.load("autocorr")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Za, Zb = best._qnorm(Ztr, Zte, 2.5)

t0 = time.time()
gtr, gte = best.cluster(Ztr, Zte, 1)
tbest = time.time() - t0
print("best time %.1fs  groups %d  acc %.3f" % (tbest, len(set(gtr)), float(ml.hits(gtr, gte, y[tr], y[te]).mean())))


def two_step(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = ml.top_vectors(S, 7)
    Uu = ml.unit_rows(U)
    lab, centres = ml.kmeans(Uu, 7, seed)
    C2 = np.stack([Uu[lab == j].mean(0) if (lab == j).any() else centres[j] for j in range(7)])
    lab2 = ((Uu[:, None] - C2[None]) ** 2).sum(2).argmin(1)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte2 = ((V[:, None] - C2[None]) ** 2).sum(2).argmin(1)
    labB = np.array([S[i, lab == j].sum() for j in range(7)] and 0)  # placeholder
    labB = np.empty(len(Ztr), int)
    for i in range(len(Ztr)):
        labB[i] = np.array([S[i, lab == j].sum() for j in range(7)]).argmax()
    gteB = np.empty(len(Zte), int)
    for i in range(len(Zte)):
        gteB[i] = np.array([T[i, lab == j].sum() for j in range(7)]).argmax()
    return lab, gte, lab2, gte2, labB, gteB


t0 = time.time()
lab, gte, lab2, gte2, labB, gteB = two_step(Za, Zb, 1)
print("two_step time %.1fs" % (time.time() - t0))
print("literal == best?", np.array_equal(lab2, gtr), np.array_equal(gte2, gte))
print("acc literal-centroid: %.3f" % float(ml.hits(lab2, gte2, y[tr], y[te]).mean()))
print("acc consensus-sum:    %.3f" % float(ml.hits(labB, gteB, y[tr], y[te]).mean()))
print("changed rows literal:", int((lab2 != gtr).sum()), " consensus:", int((labB != gtr).sum()))
```

```
script: scripts/step02.py
exit code: 0   time: 4.09 s
--- stdout ---
best time 2.1s  groups 7  acc 0.938
two_step time 1.9s
literal == best? True True
acc literal-centroid: 0.938
acc consensus-sum:    0.938
changed rows literal: 0  consensus: 5

```

## run_python Compare best vs consensus-refined assignments over 2 seeds x 9 folds on autocorr and tsfresh

```python
import time
import numpy as np
import movement_lab as ml
import best


def coassoc(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = ml.top_vectors(S, 7)
    return S, T, U, w, d


def refine(S, T, U, w, d, seed):
    Uu = ml.unit_rows(U)
    lab, centres = ml.kmeans(Uu, 7, seed)
    # consensus raw
    labB = np.empty(len(S), int)
    for i in range(len(S)):
        labB[i] = np.array([S[i, lab == j].sum() for j in range(7)]).argmax()
    gteB = np.empty(len(T), int)
    for i in range(len(T)):
        gteB[i] = np.array([T[i, lab == j].sum() for j in range(7)]).argmax()
    # consensus size-normalized
    sz = np.array([max((lab == j).sum(), 1) for j in range(7)])
    labC = np.empty(len(S), int)
    for i in range(len(S)):
        labC[i] = (np.array([S[i, lab == j].sum() for j in range(7)]) / sz).argmax()
    gteC = np.empty(len(T), int)
    for i in range(len(T)):
        gteC[i] = (np.array([T[i, lab == j].sum() for j in range(7)]) / sz).argmax()
    return lab, labB, gteB, labC, gteC


for sname in ("autocorr", "tsfresh"):
    X, y, child = ml.load(sname)
    accs = {k: [] for k in ("best", "cons", "consn", "chg")}
    for seed in (1, 2):
        for te in ml.folds(child, seed, 9):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = ml.standardize(X[tr], X[te])
            Za, Zb = best._qnorm(Ztr, Zte, 2.5)
            gtr, gte = best.cluster(Ztr, Zte, seed)
            S, T, U, w, d = coassoc(Za, Zb, seed)
            lab, labB, gteB, labC, gteC = refine(S, T, U, w, d, seed)
            accs["best"].append(float(ml.hits(gtr, gte, y[tr], y[te]).mean()))
            accs["cons"].append(float(ml.hits(labB, gteB, y[tr], y[te]).mean()))
            accs["consn"].append(float(ml.hits(labC, gteC, y[tr], y[te]).mean()))
            accs["chg"].append(int((labB != gtr).sum() + (labC != gtr).sum()))
    print(sname, {k: (round(float(np.mean(v)), 4) if k != "chg" else float(np.mean(v))) for k, v in accs.items()})
```

```
script: scripts/step03.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python Vectorized consensus refinement vs best on 9 folds each for autocorr and tsfresh, seed 1

```python
import time
import numpy as np
import movement_lab as ml
import best


def coassoc(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = ml.top_vectors(S, 7)
    return S, T, U, w, d


def refine(S, T, seed):
    Uu = ml.unit_rows(ml.top_vectors(S, 7)[1])
    lab, _ = ml.kmeans(Uu, 7, seed)
    M = np.eye(7)[lab]                      # (n x 7) one-hot
    sz = np.maximum(M.sum(0), 1)
    SB = S @ M                              # (n x 7) raw group sums
    TB = T @ M
    labB, gteB = SB.argmax(1), TB.argmax(1)
    labC, gteC = (SB / sz).argmax(1), (TB / sz).argmax(1)
    return labB, gteB, labC, gteC


t0 = time.time()
for sname in ("autocorr", "tsfresh"):
    X, y, child = ml.load(sname)
    res = {k: [] for k in ("best", "cons", "consn", "chg")}
    for te in ml.folds(child, 1, 9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        Za, Zb = best._qnorm(Ztr, Zte, 2.5)
        gtr, gte = best.cluster(Ztr, Zte, 1)
        S, T, U, w, d = coassoc(Za, Zb, 1)
        labB, gteB, labC, gteC = refine(S, T, 1)
        res["best"].append(float(ml.hits(gtr, gte, y[tr], y[te]).mean()))
        res["cons"].append(float(ml.hits(labB, gteB, y[tr], y[te]).mean()))
        res["consn"].append(float(ml.hits(labC, gteC, y[tr], y[te]).mean()))
        res["chg"].append(int((labB != gtr).sum() + (labC != gtr).sum()))
    print(sname, {k: (round(float(np.mean(v)), 4) if k != "chg" else round(float(np.mean(v)), 1)) for k, v in res.items()}, "t=%.0fs" % (time.time() - t0))
```

```
script: scripts/step04.py
exit code: 0   time: 72.24 s
--- stdout ---
autocorr {'best': 0.9005, 'cons': 0.9097, 'consn': 0.9074, 'chg': 5.1} t=36s
tsfresh {'best': 0.9769, 'cons': 0.9676, 'consn': 0.9745, 'chg': 0.4} t=72s

```

## run_python Check consensus refinement sign on spectr and mix, seed 1, 9 folds

```python
import time
import numpy as np
import movement_lab as ml
import best


def coassoc(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T


for sname in ("spectr", "mix"):
    X, y, child = ml.load(sname)
    res = {k: [] for k in ("best", "cons", "consn")}
    for te in ml.folds(child, 1, 9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        Za, Zb = best._qnorm(Ztr, Zte, 2.5)
        gtr, gte = best.cluster(Ztr, Zte, 1)
        S, T = coassoc(Za, Zb, 1)
        Uu = ml.unit_rows(ml.top_vectors(S, 7)[1])
        lab, _ = ml.kmeans(Uu, 7, 1)
        M = np.eye(7)[lab]
        sz = np.maximum(M.sum(0), 1)
        SB, TB = S @ M, T @ M
        labB, gteB = SB.argmax(1), TB.argmax(1)
        labC, gteC = (SB / sz).argmax(1), (TB / sz).argmax(1)
        res["best"].append(float(ml.hits(gtr, gte, y[tr], y[te]).mean()))
        res["cons"].append(float(ml.hits(labB, gteB, y[tr], y[te]).mean()))
        res["consn"].append(float(ml.hits(labC, gteC, y[tr], y[te]).mean()))
    print(sname, {k: round(float(np.mean(v)), 4) for k, v in res.items()})
```

```
script: scripts/step05.py
exit code: 0   time: 73.46 s
--- stdout ---
spectr {'best': 0.9907, 'cons': 0.9907, 'consn': 0.9907}
mix {'best': 0.9884, 'cons': 0.9884, 'consn': 0.9861}

```

## finish 

```
Done.
```

## Summary

I built the two-step spectral refinement on top of the current best (quantile-normalized vote_links, 30 maps, 8x8 grid, 100 passes). Key findings:

1. The literal idea is a mathematical no-op. vote_links already does exactly what the second pass prescribes: it embeds the 432x432 co-association matrix in the top-7 eigenvectors, unit-normalizes the rows, runs k-means (a centroid fixed point), and assigns test rows via their normalized co-association row against all training rows to the nearest centroid in that 7-dim space. Recomputing centroids from the resulting labels and reassigning training rows returns the identical partition; test assignment is unchanged. I verified bit-identical outputs (lab2 == gtr, gte2 == gte) on a real fold. So no score call was made for the literal version: it would simply reproduce best.py's 0.9009.

2. The only variant that actually changes assignments is a consensus reassignment (row assigned to the group with the largest summed co-association with group members, instead of nearest embedding centroid). Tested on 9 folds x seed 1: autocorr +0.009 (0.9005->0.9097), tsfresh -0.009 (0.9769->0.9676), spectr unchanged, mix unchanged/slightly worse. Mean over the four sets ~0.000 — a wash within seed noise (0.005-0.012), and it changes only ~5 training rows per fold. Not worth a score call.

Most likely reason: the proposed refinement is already contained in vote_links — spectral clustering there is k-means on unit-normalized eigenvectors with nearest-centroid test projection, so an extra centroid pass sits at the fixed point and cannot move boundaries. Guess: the small autocorr gain of consensus reassignment is fold-specific noise, since the same change loses on tsfresh where almost no rows move.
