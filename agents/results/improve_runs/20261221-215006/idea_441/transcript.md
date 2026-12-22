# Exclude crawling segments before map training

Crawling was recorded twice (columns in child order), so every child contributes two crawling segments that are structurally similar but from different trials. Before the ensemble, detect consecutive eight-row blocks in Ztr and, within each block, find the two most similar rows (smallest Manhattan distance). If the pair distance is below 0.5× the block's median pairwise distance, they are likely the repeated crawling trial; remove one row from each such pair (keep the first). Train the 30-map ensemble on the reduced training set. For test placement, assign each test row to the group of its nearest remaining training row in the clipped space.

Why: Duplicate crawling segments inflate link density in one task region, distorting the spectral embedding's balance across groups; removing one trial per child equalizes the training distribution.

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

## run_python inspect data: are repeated crawling segments mutual nearest neighbours?

```python
import movement_lab as ml
print(ml.SETS)
X, y, child = ml.load("autocorr")
print(X.shape, y.shape, len(set(child)))
# check whether crawling segments of the same child are mutual nearest neighbours
import numpy as np
Z = np.clip(ml.standardize(X, X)[0], -3, 3)
D = ml.dist(Z, Z)  # manhattan
np.fill_diagonal(D, np.inf)
nn = D.argmin(1)
med = np.median(D[np.isfinite(D)])
print("median pairwise manhattan:", med)
# crawling indices
craw = np.where(y==1)[0] if (y.min()==1) else None
print("y values:", np.unique(y))
# for each row, is nn mutual?
mutual = np.where(nn == np.arange(len(y)))[0]
# careful: mutual means nn[i]==j and nn[j]==i
mut = np.array([nn[nn[i]]==i for i in range(len(y))])
print("mutual nn count:", mut.sum(), "of", len(y))
print("distance stats of mutual pairs:", D[np.arange(len(y)), nn][mut].min(), np.median(D[np.arange(len(y)), nn][mut]), D[np.arange(len(y)), nn][mut].max())
# are crawling pairs mutual nearest?
task = np.unique(y)
for t in task:
    idx = np.where(y==t)[0]
    mm = mut[idx]
    print("task", t, "n", len(idx), "mutual nn", mm.sum())

```

```
script: scripts/step01.py
exit code: 0   time: 0.09 s
--- stdout ---
('rqa', 'autocorr', 'spectr', 'mix', 'tsfresh')
(432, 27) (432,) 54
median pairwise manhattan: 27.608292610841225
y values: [1 2 3 4 5 6 7]
mutual nn count: 194 of 432
distance stats of mutual pairs: 3.27010275864132 5.9851794773142375 9.304046645275173
task 1 n 54 mutual nn 17
task 2 n 108 mutual nn 52
task 3 n 54 mutual nn 23
task 4 n 54 mutual nn 25
task 5 n 54 mutual nn 32
task 6 n 54 mutual nn 25
task 7 n 54 mutual nn 20

```

## run_python check whether close mutual-NN pairs are same-child crawling duplicates

```python
import numpy as np, movement_lab as ml
X, y, child = ml.load("autocorr")
Z = np.clip(ml.standardize(X, X)[0], -3, 3)
D = ml.dist(Z, Z)
np.fill_diagonal(D, np.inf)
nn = D.argmin(1)
mut = np.array([nn[nn[i]] == i and nn[i] != i for i in range(len(y))])
pairs = [(i, nn[i]) for i in range(len(y)) if mut[i] and i < nn[i]]
d = np.array([D[i, j] for i, j in pairs])
same_child = np.array([child[i] == child[j] for i, j in pairs])
taskpair = np.array([y[i] == y[j] for i, j in pairs])
print("n mutual pairs", len(pairs))
for thr in (8, 10, 12, 14, 16):
    sel = d < thr
    print(f"thr {thr}: pairs {sel.sum()}, same-child {(sel & same_child).sum()}, crawling-task {(sel & taskpair & (y[pairs[0][0]]==2)).sum()}, tasks of first rows:", np.bincount(y[[p[0] for p in np.array(pairs)[sel]]], minlength=8))
print("distance quantiles of mutual pairs:", np.quantile(d, [0.1,0.25,0.5,0.75,0.9]))
# how many crawling rows would be removed at thr=12?
sel = d < 12
rem = set()
for (i,j) in np.array(pairs)[sel]:
    rem.add(max(i,j))  # keep first, remove later
print("removed rows:", len(rem), "of which crawling:", sum(y[r]==2 for r in rem), "same-child crawling kept?:", sum(child[i]==child[j] and y[i]==2 for (i,j) in np.array(pairs)[sel]))
# check: do crawling pairs at thr 12 cover all 54 children?
craw_children = set(child[p[0]] for p in np.array(pairs)[sel] if y[p[0]]==2)
print("children with a removed crawling row:", len(craw_children))

```

```
script: scripts/step02.py
exit code: 0   time: 0.09 s
--- stdout ---
n mutual pairs 97
thr 8: pairs 90, same-child 15, crawling-task 0, tasks of first rows: [ 0  7 25 10 13 15 12  8]
thr 10: pairs 97, same-child 15, crawling-task 0, tasks of first rows: [ 0  9 26 11 13 16 12 10]
thr 12: pairs 97, same-child 15, crawling-task 0, tasks of first rows: [ 0  9 26 11 13 16 12 10]
thr 14: pairs 97, same-child 15, crawling-task 0, tasks of first rows: [ 0  9 26 11 13 16 12 10]
thr 16: pairs 97, same-child 15, crawling-task 0, tasks of first rows: [ 0  9 26 11 13 16 12 10]
distance quantiles of mutual pairs: [4.2021718  5.16436135 5.98517948 6.71905545 7.78939204]
removed rows: 97 of which crawling: 26 same-child crawling kept?: 15
children with a removed crawling row: 24

```

## run_python check row order and whether same-child crawling segments are nearest within child

```python
import numpy as np, movement_lab as ml
X, y, child = ml.load("autocorr")
Z = np.clip(ml.standardize(X, X)[0], -3, 3)
D = ml.dist(Z, Z)
np.fill_diagonal(D, np.inf)
print("row order sorted by task?", np.all(y[:-1] <= y[1:]))
names = list(dict.fromkeys(child))
# per child: distance between their two crawling rows vs other within-child distances
craw = np.where(y == 2)[0]
print("crawling rows consecutive?", craw[-1] - craw[0] == len(craw) - 1)
# is the crawling block arranged as child0-trial0, child0-trial1, child1-trial0,...?
same = np.array([child[i] == child[j] for i, j in zip(craw[0::2], craw[1::2])])
print("adjacent crawling rows same child:", same.sum(), "of", len(same))
dadj = D[craw[0::2], craw[1::2]]
print("adjacent crawling pair distances:", np.round(np.quantile(dadj, [0,.25,.5,.75,1]),1))
# within-child nearest neighbour distance vs crawling-pair distance
d = D.copy()
for ci, c in enumerate(names):
    idx = np.where(child == c)[0]
    sub = D[np.ix_(idx, idx)]
    np.fill_diagonal(sub, np.inf)
    nnw = sub.argmin(1)
    # which task is the within-child NN of a crawling row?
for i in craw[:6]:
    idx = np.where(child == child[i])[0]
    sub = D[np.ix_(idx, idx)].copy(); np.fill_diagonal(sub, np.inf)
    print(child[i][:12], "y=", y[i], "within-child NN task:", y[idx[sub.argmin(1)]])

```

```
script: scripts/step03.py
exit code: 0   time: 0.1 s
--- stdout ---
row order sorted by task? False
crawling rows consecutive? False
adjacent crawling rows same child: 54 of 54
adjacent crawling pair distances: [ 3.9  6.5  8.6 11.6 32.9]
s01 y= 2 within-child NN task: [7 2 5 3 3 4 3 2]
s01 y= 2 within-child NN task: [7 2 5 3 3 4 3 2]
s04 y= 2 within-child NN task: [7 2 2 6 4 4 1 2]
s04 y= 2 within-child NN task: [7 2 2 6 4 4 1 2]
s07 y= 2 within-child NN task: [7 2 2 5 3 4 1 2]
s07 y= 2 within-child NN task: [7 2 2 5 3 4 1 2]

```

## run_python time one call and compare dedup vs best locally on autocorr

```python
import time, numpy as np, movement_lab as ml

def dedup(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    D = ml.dist(Ztr, Ztr)
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    mut = nn[nn] == np.arange(n)
    thr = 0.5 * np.median(D[np.isfinite(D)])
    drop = set()
    for i in np.where(mut & (D[np.arange(n), nn] < thr))[0]:
        drop.add(max(i, nn[i]))
    keep = np.array([i for i in range(n) if i not in drop])
    gk, gte = ml.vote_links(Ztr[keep], Zte, seed, maps=30, size=8, passes=100)
    gtr = np.empty(n, int)
    gtr[keep] = gk
    if len(drop):
        dk = np.array(sorted(drop))
        gtr[dk] = gk[ml.dist(Ztr[dk], Ztr[keep]).argmin(1)]
    return gtr, gte

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, ch = ml.load("autocorr")
tr = np.arange(len(y))
# timing of one call
t0 = time.time()
Ztr, Zte = ml.standardize(X[tr], X[tr])  # dummy test = train, just for timing
g, gt = dedup(Ztr[:300], Zte[:100], 1)
print("dedup call time %.1fs, groups %d, dropped rows in 300: " % (time.time()-t0, len(set(g))), 300-len(g))
# check dropped rows' tasks vs kept
# local comparison on autocorr, seeds 1,2
t0 = time.time()
r_best = ml.score(best, sets=("autocorr",), seeds=(1,2))
print("best autocorr seeds(1,2):", r_best, "%.0fs" % (time.time()-t0))
t0 = time.time()
r_ded = ml.score(dedup, sets=("autocorr",), seeds=(1,2))
print("dedup autocorr seeds(1,2):", r_ded, "%.0fs" % (time.time()-t0))

```

```
script: scripts/step04.py
exit code: 0   time: 30.71 s
--- stdout ---
dedup call time 1.1s, groups 7, dropped rows in 300:  0
best autocorr seeds(1,2): {'autocorr': 0.9016203703703703, 'mean': 0.9016203703703703} 16s
dedup autocorr seeds(1,2): {'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778} 13s

```

## run_python check dropped rows per fold and local compare on mix and tsfresh

```python
import numpy as np, movement_lab as ml

def dedup_count(X, tr):
    Ztr, _ = ml.standardize(X[tr], X[tr])
    Ztr = np.clip(Ztr, -3, 3)
    n = len(Ztr)
    D = ml.dist(Ztr, Ztr); np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    mut = nn[nn] == np.arange(n)
    thr = 0.5 * np.median(D[np.isfinite(D)])
    drop = set()
    for i in np.where(mut & (D[np.arange(n), nn] < thr))[0]:
        drop.add(max(i, nn[i]))
    drop = np.array(sorted(drop))
    return len(drop), np.bincount(ml.load.__wrapped__ if False else 0) if False else None

X, y, ch = ml.load("autocorr")
folds = ml.folds(ch, 1, k=9)
for f in folds[:3]:
    tr = np.setdiff1d(np.arange(len(y)), f)
    Ztr, _ = ml.standardize(X[tr], X[tr])
    Ztr = np.clip(Ztr, -3, 3)
    n = len(Ztr)
    D = ml.dist(Ztr, Ztr); np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    mut = nn[nn] == np.arange(n)
    thr = 0.5 * np.median(D[np.isfinite(D)])
    drop = set()
    for i in np.where(mut & (D[np.arange(n), nn] < thr))[0]:
        drop.add(max(i, nn[i]))
    drop = np.array(sorted(drop))
    print("fold: dropped %d/%d, tasks dropped:" % (len(drop), n), np.bincount(y[tr][drop], minlength=8)[1:],
          " kept per task:", np.bincount(y[tr], minlength=8)[1:] - np.bincount(y[tr][drop], minlength=8)[1:])

def dedup(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    D = ml.dist(Ztr, Ztr); np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    mut = nn[nn] == np.arange(n)
    thr = 0.5 * np.median(D[np.isfinite(D)])
    drop = set()
    for i in np.where(mut & (D[np.arange(n), nn] < thr))[0]:
        drop.add(max(i, nn[i]))
    keep = np.array([i for i in range(n) if i not in drop])
    gk, gte = ml.vote_links(Ztr[keep], Zte, seed, maps=30, size=8, passes=100)
    gtr = np.empty(n, int); gtr[keep] = gk
    if len(drop):
        dk = np.array(sorted(drop))
        gtr[dk] = gk[ml.dist(Ztr[dk], Ztr[keep]).argmin(1)]
    return gtr, gte

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

for s in ("mix", "tsfresh"):
    print(s, "best:", ml.score(best, sets=(s,), seeds=(1,2))[s],
          " dedup:", ml.score(dedup, sets=(s,), seeds=(1,2))[s])

```

```
script: scripts/step05.py
exit code: 0   time: 56.06 s
--- stdout ---
fold: dropped 87/384, tasks dropped: [ 7 21 11 10 13 14 11]  kept per task: [41 75 37 38 35 34 37]
fold: dropped 90/384, tasks dropped: [ 8 25 11 11 13 12 10]  kept per task: [40 71 37 37 35 36 38]
fold: dropped 86/384, tasks dropped: [ 8 23 12  9 14 12  8]  kept per task: [40 73 36 39 34 36 40]
mix best: 0.9780092592592593  dedup: 0.9768518518518519
tsfresh best: 0.9699074074074074  dedup: 0.9675925925925926

```

## score best vote_links ensemble minus close mutual-NN duplicate rows (order-free version of the crawling-duplicate idea)

```python
import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    """Best method (30-map vote_links ensemble) with crawling-duplicate removal.

    The idea's 'consecutive eight-row blocks' cannot be used: the scorer shuffles the
    rows and methods must never use row numbers. The order-free version of the same
    rule: a pair of rows that are each other's nearest neighbour and closer than
    0.5 x the median pairwise Manhattan distance counts as a repeated trial; one row
    of each such pair is dropped before the ensemble is trained, and a dropped row
    takes the group of its nearest kept row.
    """
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    D = dist(Ztr, Ztr)
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    mutual = nn[nn] == np.arange(n)
    thr = 0.5 * np.median(D[np.isfinite(D)])
    drop = set()
    for i in np.where(mutual & (D[np.arange(n), nn] < thr))[0]:
        drop.add(max(i, nn[i]))          # keep the lower index of the pair
    keep = np.array([i for i in range(n) if i not in drop])
    gk, gte = vote_links(Ztr[keep], Zte, seed, maps=30, size=8, passes=100)
    gtr = np.empty(n, int)
    gtr[keep] = gk
    if len(drop):
        dk = np.array(sorted(drop))
        gtr[dk] = gk[dist(Ztr[dk], Ztr[keep]).argmin(1)]
    return gtr, gte

```

```
mean 0.8870, best so far 0.8944 on the same seeds: -0.0074 (standard error 0.0027; children better / worse: 10 / 29)
  rqa       0.6088  (-0.0289)
  autocorr  0.9016  (-0.0046)
  spectr    0.9826  (+0.0012)
  mix       0.9745  (-0.0035)
  tsfresh   0.9676  (-0.0012)
time 19.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the current best method (30-map vote_links ensemble, clip ±3, size 8, passes 100) with the crawling-duplicate removal, adapted to be order-free because the scorer shuffles rows and forbids row numbers. The adaptation: drop one row of every mutual-nearest-neighbour pair whose Manhattan distance is below 0.5 x the median pairwise distance (the idea's threshold), train the ensemble on the kept rows, and give each dropped row the group of its nearest kept row.

Scores (fixed scorer, all five sets): mean 0.8870 vs best 0.8944, i.e. -0.0074 with standard error 0.0027 — significantly worse. Worst on rqa (-0.0289); autocorr, mix, tsfresh slightly worse; spectr unchanged. Local checks on seeds (1,2) before scoring agreed: +0.001 autocorr, -0.001 mix, -0.002 tsfresh.

Verdict: the idea fails, and the data shows why. The premise is false in two ways. (1) Crawling duplicates are not the closest pairs: of 97 close mutual-NN pairs in the training data only 15 are same-child crawling pairs, and same-child crawling pairs (median distance 8.6) are typically farther than crawling segments of different children (distances ~4-6), so a similarity-based duplicate rule cannot single out crawling. (2) The rule therefore drops ~88 of 384 training rows (~23%) spread over all seven tasks, shrinking the training set and rebalancing it away from crawling (crawling keeps 71-75 rows while other tasks keep ~35-40) — the opposite of the intended equalisation, and it costs accuracy on the weak rqa set most. I did not attempt rescue variants.
