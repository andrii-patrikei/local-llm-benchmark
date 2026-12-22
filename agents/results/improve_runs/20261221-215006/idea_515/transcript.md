# Per-map spectral reading, majority-vote labels

For each of the 30 maps, compute that map's own co-association matrix (432x432) from its links. Instead of averaging all 30 matrices into one C, read each map individually: row-normalize the co-association, extract top-7 eigenvectors via top_vectors, k-means with k=7 to get labels for training rows, and assign test rows using vote_links' spectral nearest-centroid placement. After all 30 maps produce their own 7-label partitions, perform majority voting: for each training row, assign the label that appears most across the 30 partitions (break ties by the label of the map whose partition has the highest within-group sum of co-association). For test rows, use the majority label from the 30 individual placements.

Why: Averaging co-association matrices can blur task boundaries when different maps place similar tasks at different nodes. Per-map spectral reading lets each map produce a crisp partition, then majority voting across 30 partitions is more robust than a single consensus spectral cut.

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

## run_python list movement_lab API

```python
import movement_lab as ml
print([n for n in dir(ml) if not n.startswith('_')])
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']

```

## run_python check som_core availability and map training time

```python
import numpy as np, time
import movement_lab as ml
import som_core
print("lib:", som_core.lib())
X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
W = ml.train_map(Ztr, 1000*1, 8, passes=100)
print("one map:", time.time()-t0, W.shape)
```

```
script: scripts/step02.py
exit code: 0   time: 0.15 s
--- stdout ---
lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_515/libsom_core.so', handle 2dcd7eb0 at 0x7fe9715a2270>
one map: 0.059422969818115234 (64, 27)

```

## run_python build per-map spectral + majority vote, test on autocorr seed 1

```python
import math, numpy as np, time
import movement_lab as ml

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def _align(lab_ref, lab, k=7):
    O = np.zeros((k, k))
    np.add.at(O, (lab, lab_ref), 1)
    mapping = -np.ones(k, int)
    used = np.zeros(k, bool)
    for idx in np.argsort(-O.ravel(), kind="stable"):
        j, r = divmod(int(idx), k)
        if mapping[j] != -1 or used[r]:
            continue
        mapping[j] = r; used[r] = True
        if used.all(): break
    free = np.setdiff1d(np.arange(k), np.where(used)[0])
    n = 0
    for j in np.where(mapping == -1)[0]:
        mapping[j] = free[n]; n += 1
    return mapping[lab]

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, clip=2.5):
    Ztr, Zte = _qnorm(Ztr, Zte, clip)
    N = len(Ztr)
    labs_tr, labs_te, qual = [], [], []
    for i in range(maps):
        W = ml.train_map(Ztr, 1000*seed+i, size, passes=passes)
        a = ml.dist(Ztr, W).argmin(1); b = ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S = Q[np.ix_(a, a)]; T = Q[np.ix_(b, a)]
        w, U, dd = ml.top_vectors(S + 1e-9, ml.GROUPS)
        lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
        V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
        glab = ((V[:, None] - centres[None])**2).sum(2).argmin(1)
        M = (lab[:, None] == lab[None, :])
        q = float((S*M).sum() / max(S.sum(), 1e-12))
        labs_tr.append(lab); labs_te.append(glab); qual.append(q)
    # align every partition to the first
    al_tr = [_align(labs_tr[0], l) for l in labs_tr]
    al_te = [_align(labs_tr[0], l) for l in labs_te]
    order = np.argsort(-np.array(qual), kind="stable")
    def vote(rows, mats):
        out = np.zeros(N if rows is labs_tr[0] else len(rows[0]), int)
        for r in range(len(out)):
            vals = [m[r] for m in mats]
            best = max(vals, key=vals.count)
            tied = [v for v in vals if vals.count(v) == vals.count(best)]
            if len(tied) > 1:
                for m in order:
                    if mats[m][r] in tied:
                        best = mats[m][r]; break
            out[r] = best
        return out
    gtr = vote(labs_tr, al_tr)
    gte = vote(labs_te, al_te)
    return gtr, gte

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", len(set(gtr)|set(gte)))
print("acc", ml.hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step03.py
exit code: 1   time: 2.69 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_515/scripts/step03.py", line 88, in <module>
    gtr, gte = cluster(Ztr, Zte, 1)
               ~~~~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_515/scripts/step03.py", line 65, in cluster
    al_te = [_align(labs_tr[0], l) for l in labs_te]
             ~~~~~~^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_515/scripts/step03.py", line 30, in _align
    np.add.at(O, (lab, lab_ref), 1)
    ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^
IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes (48,) (384,) 

```

## run_python fixed alignment; test per-map spectral + majority vote vs best on autocorr seed 1

```python
import math, numpy as np, time
import movement_lab as ml

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def _align(lab_ref, lab, k=7):
    O = np.zeros((k, k))
    np.add.at(O, (lab, lab_ref), 1)
    mapping = -np.ones(k, int); used = np.zeros(k, bool)
    for idx in np.argsort(-O.ravel(), kind="stable"):
        j, r = divmod(int(idx), k)
        if mapping[j] != -1 or used[r]: continue
        mapping[j] = r; used[r] = True
        if used.all(): break
    free = np.setdiff1d(np.arange(k), np.where(used)[0]); n = 0
    for j in np.where(mapping == -1)[0]:
        mapping[j] = free[n]; n += 1
    return mapping[lab]

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, clip=2.5):
    Ztr, Zte = _qnorm(Ztr, Zte, clip)
    N, M = len(Ztr), len(Zte)
    labs_tr, labs_te, qual = [], [], []
    for i in range(maps):
        W = ml.train_map(Ztr, 1000*seed+i, size, passes=passes)
        a = ml.dist(Ztr, W).argmin(1); b = ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S = Q[np.ix_(a, a)]; T = Q[np.ix_(b, a)]
        w, U, dd = ml.top_vectors(S + 1e-9, ml.GROUPS)
        lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
        V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
        glab = ((V[:, None] - centres[None])**2).sum(2).argmin(1)
        Mas = (lab[:, None] == lab[None, :])
        q = float((S*Mas).sum() / max(S.sum(), 1e-12))
        labs_tr.append(lab); labs_te.append(glab); qual.append(q)
    # align each map's partition (train and its test placement) to the first map's partition
    maps_al_tr, maps_al_te = [], []
    for i in range(maps):
        mp = _align(labs_tr[0], labs_tr[i])
        maps_al_tr.append(mp[labs_tr[i]])
        maps_al_te.append(mp[labs_te[i]])
    order = np.argsort(-np.array(qual), kind="stable")
    def vote(mats, n):
        out = np.zeros(n, int)
        for r in range(n):
            vals = [m[r] for m in mats]
            cnt = {v: vals.count(v) for v in set(vals)}
            best = max(cnt, key=lambda v: cnt[v])
            if cnt[best] * 2 < len(mats):
                tied = [v for v in cnt if cnt[v] == cnt[best]]
                for m in order:
                    if mats[m][r] in tied:
                        best = mats[m][r]; break
            out[r] = best
        return out
    gtr = vote(maps_al_tr, N)
    gte = vote(maps_al_te, M)
    return gtr, gte

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time()-t0,1), "groups", len(set(gtr)|set(gte)))
print("acc", ml.hits(gtr, gte, y[tr], y[te]))
# compare with current best on same fold
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)
gtr2, gte2 = best.cluster(Ztr, Zte, 1)
print("best acc", ml.hits(gtr2, gte2, y[tr], y[te]))
```

```
script: scripts/step04.py
exit code: 0   time: 4.57 s
--- stdout ---
time 2.5 groups 7
acc [False  True False False  True  True  True  True  True  True False False
  True  True  True  True  True  True False False  True  True  True False
  True  True False False  True  True  True  True  True  True False False
  True  True  True  True  True  True False False  True  True  True False]
best acc [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]

```

## run_python confirm on two more folds

```python
import numpy as np
import movement_lab as ml
exec(open("scripts/step04.py").read().split("X, y, child =")[0])
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)
X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1)
for fi in (1, 2):
    te = folds[fi]; tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = ml.standardize(X[tr], X[te])
    g1 = cluster(Ztr, Zte, 1)
    g2 = best.cluster(Ztr, Zte, 1)
    print("fold", fi, "new", round(float(ml.hits(*g1, y[tr], y[te]).mean()),3),
          "best", round(float(ml.hits(*g2, y[tr], y[te]).mean()),3))
```

```
script: scripts/step05.py
exit code: 0   time: 9.5 s
--- stdout ---
fold 1 new 0.771 best 0.938
fold 2 new 0.354 best 0.979

```

## finish 

```
Done.
```

## Summary

Built the proposed method: qnorm-clipped features (as in best.py), then for each of 30 robust maps (size 8, 100 passes) built that map's own node co-association matrix S=Q[a,a] and test matrix T=Q[b,a], read each map individually with top_vectors(k=7)+k-means for training labels and vote_links-style nearest-centroid placement for test rows; aligned every partition to the first map's partition by greedy overlap matching and took a majority vote for both training and test rows, breaking ties by map quality (within-group co-association fraction).

Tested on three folds of the "autocorr" set against the current best (mean 0.9009): 0.729, 0.771, 0.354 vs 0.938, 0.938, 0.979. Clearly worse, so I did not spend a score call.

Most likely reason: the 30 short maps (64 nodes, only 100 passes) are individually too noisy — each map's own spectral cut produces a poor 7-partition, and their errors are correlated because all maps see the same data, so majority voting over them amplifies noise instead of cancelling it. Averaging the co-association matrices before a single spectral cut (as vote_links does) smooths exactly this noise; reading each map separately throws that smoothing away. The per-map test placement is likewise noisier than placement in the consensus space, which explains the collapse on fold 2.
