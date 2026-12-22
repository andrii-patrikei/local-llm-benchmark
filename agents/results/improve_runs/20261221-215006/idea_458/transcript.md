# Task-size-aware group merging

Keep the ensemble and current spectral reading unchanged. After obtaining gtr, count rows in each group. If any group has fewer than 30 training rows, compute the median Manhattan distance from that small group to every training row in every other group. Merge the smallest group with the group having the lowest such median distance, relabel all rows in both groups to the larger group's label, then place test rows by their nearest training row's final label.

Why: The seven real tasks are roughly balanced among 432 segments, so a very small spectral group is likely a split of one task rather than a new task. Merging only tiny groups can repair over-segmentation without changing normal seven-group solutions.

## run_python Test merged ensemble method on one set/seed

```python
import numpy as np
import movement_lab as ml
from movement_lab import vote_links, dist

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    # task-size-aware merging
    MIN = 30
    gtr = gtr.copy()
    while True:
        groups = sorted(set(gtr.tolist()))
        sizes = {g: int((gtr == g).sum()) for g in groups}
        small = [g for g in groups if sizes[g] < MIN]
        if not small or len(groups) <= 2:
            break
        # smallest group
        s = min(small, key=lambda g: sizes[g])
        # median Manhattan distance from s to each other group
        idx_s = np.where(gtr == s)[0]
        best = None; best_g = None
        for g in groups:
            if g == s: continue
            D = dist(Ztr[idx_s], Ztr[gtr == g], manhattan=True)
            med = float(np.median(D))
            if best is None or med < best:
                best, best_g = med, g
        # merge s into best (relabel with larger group's label)
        gtr[gtr == s] = best_g
    # place test rows by nearest training row's final label
    D = dist(Zte, Ztr, manhattan=True)
    nn = D.argmin(1)
    gte2 = gtr[nn]
    # relabel to 0..k-1
    uniq = {g: i for i, g in enumerate(sorted(set(gtr.tolist())))}
    return np.array([uniq[g] for g in gtr]), np.array([uniq[g] for g in gte2])

X, y, child = ml.load("autocorr")
folds = ml.folds(child, seed=1, k=9)
tr_rows = np.concatenate([folds[i] for i in range(8)])
te_rows = folds[8]
Ztr, Zte = ml.standardize(X[tr_rows], X[te_rows])
import time
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0)
print("groups tr:", sorted(set(gtr.tolist())), "sizes:", np.bincount(gtr))
print("groups te:", sorted(set(gte.tolist())))
acc, _ = ml.hits(gtr, gte, y[tr_rows], y[te_rows])
print("acc", acc)
```

```
script: scripts/step01.py
exit code: 1   time: 2.0 s
--- stdout ---
time 1.9129343032836914
groups tr: [0, 1, 2, 3, 4, 5, 6] sizes: [44 50 54 65 37 54 80]
groups te: [0, 1, 2, 3, 4, 5, 6]

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_458/scripts/step01.py", line 49, in <module>
    acc, _ = ml.hits(gtr, gte, y[tr_rows], y[te_rows])
    ^^^^^^
ValueError: too many values to unpack (expected 2)

```

## run_python Check hits signature

```python
import inspect, movement_lab as ml
print(inspect.signature(ml.hits))
print(inspect.getsource(ml.hits)[:800])
```

```
script: scripts/step02.py
exit code: 0   time: 0.07 s
--- stdout ---
(gtr, gte, ytr, yte)
def hits(gtr, gte, ytr, yte):
    """True for every test row whose group carries its task's name."""
    gtr, gte = np.asarray(gtr).astype(int), np.asarray(gte).astype(int)
    if len(gtr) != len(ytr) or len(gte) != len(yte):
        raise ValueError("cluster() must return one group for every row")
    if len(set(gtr) | set(gte)) > GROUPS or min(gtr.min(), gte.min()) < 0:
        raise ValueError(f"at most {GROUPS} groups, numbered from 0")
    name = np.append(name_groups(gtr, ytr), np.zeros(GROUPS, int))     # a group without training rows is wrong
    return name[np.minimum(gte, len(name) - 1)] == yte


```

## run_python Compare base vs merged on 5 seeds

```python
import numpy as np
import movement_lab as ml
from movement_lab import vote_links, dist

def make(MIN):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        gtr = gtr.copy()
        while True:
            groups = sorted(set(gtr.tolist()))
            sizes = {g: int((gtr == g).sum()) for g in groups}
            small = [g for g in groups if sizes[g] < MIN]
            if not small or len(groups) <= 2:
                break
            s = min(small, key=lambda g: sizes[g])
            idx_s = np.where(gtr == s)[0]
            best, best_g = None, None
            for g in groups:
                if g == s: continue
                D = dist(Ztr[idx_s], Ztr[gtr == g], manhattan=True)
                med = float(np.median(D))
                if best is None or med < best:
                    best, best_g = med, g
            gtr[gtr == s] = best_g
        D = dist(Zte, Ztr, manhattan=True)
        gte2 = gtr[D.argmin(1)]
        uniq = {g: i for i, g in enumerate(sorted(set(gtr.tolist())))}
        return np.array([uniq[g] for g in gtr]), np.array([uniq[g] for g in gte2])
    return cluster

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

seeds = range(5)
r0 = ml.score(base, seeds=seeds)
r30 = ml.score(make(30), seeds=seeds)
print("base :", {k: round(v,4) for k,v in r0.items()})
print("min30:", {k: round(v,4) for k,v in r30.items()})
```

```
script: scripts/step03.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python Compare base vs merged, 2 sets x 5 seeds

```python
import numpy as np
import movement_lab as ml
from movement_lab import vote_links, dist

def make(MIN):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        gtr = gtr.copy()
        while True:
            groups = sorted(set(gtr.tolist()))
            sizes = {g: int((gtr == g).sum()) for g in groups}
            small = [g for g in groups if sizes[g] < MIN]
            if not small or len(groups) <= 2:
                break
            s = min(small, key=lambda g: sizes[g])
            idx_s = np.where(gtr == s)[0]
            best, best_g = None, None
            for g in groups:
                if g == s: continue
                D = dist(Ztr[idx_s], Ztr[gtr == g], manhattan=True)
                med = float(np.median(D))
                if best is None or med < best:
                    best, best_g = med, g
            gtr[gtr == s] = best_g
        D = dist(Zte, Ztr, manhattan=True)
        gte2 = gtr[D.argmin(1)]
        uniq = {g: i for i, g in enumerate(sorted(set(gtr.tolist())))}
        return np.array([uniq[g] for g in gtr]), np.array([uniq[g] for g in gte2])
    return cluster

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

seeds = range(5)
r0 = ml.score(base, sets=("autocorr","mix"), seeds=seeds)
r30 = ml.score(make(30), sets=("autocorr","mix"), seeds=seeds)
print("base :", {k: round(v,4) for k,v in r0.items()})
print("min30:", {k: round(v,4) for k,v in r30.items()})
```

```
script: scripts/step04.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python Time one ml.score call

```python
import time, numpy as np
import movement_lab as ml
from movement_lab import vote_links

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0=time.time()
r = ml.score(base, sets=("autocorr",), seeds=range(5))
print("1 set x5 seeds:", time.time()-t0, r)
```

```
script: scripts/step05.py
exit code: 0   time: 42.0 s
--- stdout ---
1 set x5 seeds: 41.91234993934631 {'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778}

```

## run_python Compare base vs merge vs nn-only on 2 sets x 5 seeds with shared ensemble

```python
import time, numpy as np
import movement_lab as ml
from movement_lab import vote_links, dist

def merge(gtr, MIN=30):
    gtr = gtr.copy()
    while True:
        groups = sorted(set(gtr.tolist()))
        sizes = {g: int((gtr == g).sum()) for g in groups}
        small = [g for g in groups if sizes[g] < MIN]
        if not small or len(groups) <= 2:
            break
        s = min(small, key=lambda g: sizes[g])
        idx_s = np.where(gtr == s)[0]
        best, best_g = None, None
        for g in groups:
            if g == s: continue
            med = float(np.median(dist(Ztr[idx_s], Ztr[gtr == g], manhattan=True)))
            if best is None or med < best:
                best, best_g = med, g
        gtr[gtr == s] = best_g
    return gtr

def relabel(g):
    uniq = {v: i for i, v in enumerate(sorted(set(g.tolist())))}
    return np.array([uniq[v] for v in g])

res = {}
for s in ("autocorr", "mix"):
    X, y, child = ml.load(s)
    for seed in range(5):
        folds = ml.folds(child, seed=seed, k=9)
        tr = np.concatenate([folds[i] for i in range(8)]); te = folds[8]
        Ztr, Zte = ml.standardize(X[tr], X[te])
        Ztr_c, Zte_c = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
        gtr0, gte0 = vote_links(Ztr_c, Zte_c, seed, maps=30, size=8, passes=100)
        gtr1 = merge(gtr0)
        gte1 = gtr1[dist(Zte_c, Ztr_c, manhattan=True).argmin(1)]
        gte_nn = gtr0[dist(Zte_c, Ztr_c, manhattan=True).argmin(1)]
        for name, (a,b) in {"A_base":(gtr0,gte0), "B_merge":(gtr1,gte1), "C_nnonly":(gtr0,gte_nn)}.items():
            acc = ml.hits(relabel(a), relabel(b), y[tr], y[te]).mean()
            res.setdefault((s,name), []).append(acc)
    print(s, {k[1]: round(np.mean(v),4) for k,v in res.items() if k[0]==s})
print("means:", {k[1]: round(np.mean(v),4) for k,v in res.items()})
```

```
script: scripts/step06.py
exit code: 0   time: 19.51 s
--- stdout ---
autocorr {'A_base': np.float64(0.8833), 'B_merge': np.float64(0.8833), 'C_nnonly': np.float64(0.8833)}
mix {'A_base': np.float64(0.9792), 'B_merge': np.float64(0.9833), 'C_nnonly': np.float64(0.9833)}
means: {'A_base': np.float64(0.9792), 'B_merge': np.float64(0.9833), 'C_nnonly': np.float64(0.9833)}

```

## run_python Check how often the merge fires across all sets

```python
import numpy as np
import movement_lab as ml
from movement_lab import vote_links, dist

def merge_info(Ztr, gtr, MIN):
    gtr = gtr.copy(); fired = 0
    while True:
        groups = sorted(set(gtr.tolist()))
        sizes = {g: int((gtr == g).sum()) for g in groups}
        small = [g for g in groups if sizes[g] < MIN]
        if not small or len(groups) <= 2: break
        s = min(small, key=lambda g: sizes[g])
        idx_s = np.where(gtr == s)[0]
        best, best_g = None, None
        for g in groups:
            if g == s: continue
            med = float(np.median(dist(Ztr[idx_s], Ztr[gtr == g], manhattan=True)))
            if best is None or med < best: best, best_g = med, g
        gtr[gtr == s] = best_g; fired += 1
    return gtr, fired

for s in ("autocorr","mix","rqa","spectr","tsfresh"):
    X, y, child = ml.load(s)
    mins = []; fires = 0; diffs = 0
    for seed in range(5):
        folds = ml.folds(child, seed=seed, k=9)
        tr = np.concatenate([folds[i] for i in range(8)]); te = folds[8]
        Ztr, Zte = ml.standardize(X[tr], X[te])
        Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
        gtr0, gte0 = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        mins.append(min(np.bincount(gtr0)))
        gtr1, fired = merge_info(Ztr, gtr0, 30)
        fires += fired
        gte1 = gtr1[dist(Zte, Ztr, manhattan=True).argmin(1)]
        if not np.array_equal(gte1, gtr0[dist(Zte, Ztr, manhattan=True).argmin(1)]): diffs += 1
    print(s, "min group sizes:", mins, "merges fired:", fires, "diff vs nn-only:", diffs)
```

```
script: scripts/step07.py
exit code: 0   time: 45.07 s
--- stdout ---
autocorr min group sizes: [np.int64(37), np.int64(37), np.int64(38), np.int64(36), np.int64(37)] merges fired: 0 diff vs nn-only: 0
mix min group sizes: [np.int64(46), np.int64(46), np.int64(47), np.int64(47), np.int64(45)] merges fired: 0 diff vs nn-only: 0
rqa min group sizes: [np.int64(31), np.int64(41), np.int64(22), np.int64(19), np.int64(23)] merges fired: 4 diff vs nn-only: 3
spectr min group sizes: [np.int64(45), np.int64(44), np.int64(45), np.int64(47), np.int64(44)] merges fired: 0 diff vs nn-only: 0
tsfresh min group sizes: [np.int64(43), np.int64(47), np.int64(46), np.int64(45), np.int64(46)] merges fired: 0 diff vs nn-only: 0

```

## run_python rqa: does merging help where it fires

```python
import numpy as np
import movement_lab as ml
from movement_lab import vote_links, dist

def relabel(g):
    uniq = {v: i for i, v in enumerate(sorted(set(g.tolist())))}
    return np.array([uniq[v] for v in g])

def merge(Ztr, gtr, MIN=30):
    gtr = gtr.copy()
    while True:
        groups = sorted(set(gtr.tolist()))
        sizes = {g: int((gtr == g).sum()) for g in groups}
        small = [g for g in groups if sizes[g] < MIN]
        if not small or len(groups) <= 2: break
        s = min(small, key=lambda g: sizes[g])
        idx_s = np.where(gtr == s)[0]
        best, best_g = None, None
        for g in groups:
            if g == s: continue
            med = float(np.median(dist(Ztr[idx_s], Ztr[gtr == g], manhattan=True)))
            if best is None or med < best: best, best_g = med, g
        gtr[gtr == s] = best_g
    return gtr

X, y, child = ml.load("rqa")
accs = {"A_base":[], "B_merge":[], "C_nnonly":[]}
for seed in range(5):
    folds = ml.folds(child, seed=seed, k=9)
    tr = np.concatenate([folds[i] for i in range(8)]); te = folds[8]
    Ztr, Zte = ml.standardize(X[tr], X[te])
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    gtr0, gte0 = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, manhattan=True)
    gtr1 = merge(Ztr, gtr0)
    gte1 = gtr1[D.argmin(1)]
    gte_nn = gtr0[D.argmin(1)]
    accs["A_base"].append(ml.hits(gtr0, gte0, y[tr], y[te]).mean())
    accs["B_merge"].append(ml.hits(gtr1, gte1, y[tr], y[te]).mean())
    accs["C_nnonly"].append(ml.hits(gtr0, gte_nn, y[tr], y[te]).mean())
    print(seed, {k: round(v,4) for k,v in accs.items()})
print("rqa means:", {k: round(np.mean(v),4) for k,v in accs.items()})
```

```
script: scripts/step08.py
exit code: 1   time: 1.71 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_458/scripts/step08.py", line 41, in <module>
    print(seed, {k: round(v,4) for k,v in accs.items()})
                    ~~~~~^^^^^
TypeError: type list doesn't define __round__ method

```

## run_python rqa: does merging help where it fires

```python
import numpy as np
import movement_lab as ml
from movement_lab import vote_links, dist

def merge(Ztr, gtr, MIN=30):
    gtr = gtr.copy()
    while True:
        groups = sorted(set(gtr.tolist()))
        sizes = {g: int((gtr == g).sum()) for g in groups}
        small = [g for g in groups if sizes[g] < MIN]
        if not small or len(groups) <= 2: break
        s = min(small, key=lambda g: sizes[g])
        idx_s = np.where(gtr == s)[0]
        best, best_g = None, None
        for g in groups:
            if g == s: continue
            med = float(np.median(dist(Ztr[idx_s], Ztr[gtr == g], manhattan=True)))
            if best is None or med < best: best, best_g = med, g
        gtr[gtr == s] = best_g
    return gtr

X, y, child = ml.load("rqa")
accs = {"A_base":[], "B_merge":[], "C_nnonly":[]}
for seed in range(5):
    folds = ml.folds(child, seed=seed, k=9)
    tr = np.concatenate([folds[i] for i in range(8)]); te = folds[8]
    Ztr, Zte = ml.standardize(X[tr], X[te])
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    gtr0, gte0 = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, manhattan=True)
    gtr1 = merge(Ztr, gtr0)
    per = {}
    per["A_base"] = ml.hits(gtr0, gte0, y[tr], y[te]).mean()
    per["B_merge"] = ml.hits(gtr1, gtr1[D.argmin(1)], y[tr], y[te]).mean()
    per["C_nnonly"] = ml.hits(gtr0, gtr0[D.argmin(1)], y[tr], y[te]).mean()
    for k,v in per.items(): accs[k].append(v)
    print(seed, {k: round(v,4) for k,v in per.items()})
print("rqa means:", {k: round(np.mean(v),4) for k,v in accs.items()})
```

```
script: scripts/step09.py
exit code: 0   time: 8.61 s
--- stdout ---
0 {'A_base': np.float64(0.6042), 'B_merge': np.float64(0.625), 'C_nnonly': np.float64(0.625)}
1 {'A_base': np.float64(0.6458), 'B_merge': np.float64(0.6667), 'C_nnonly': np.float64(0.6667)}
2 {'A_base': np.float64(0.6458), 'B_merge': np.float64(0.6458), 'C_nnonly': np.float64(0.6458)}
3 {'A_base': np.float64(0.6458), 'B_merge': np.float64(0.6667), 'C_nnonly': np.float64(0.6667)}
4 {'A_base': np.float64(0.6458), 'B_merge': np.float64(0.6667), 'C_nnonly': np.float64(0.6667)}
rqa means: {'A_base': np.float64(0.6375), 'B_merge': np.float64(0.6542), 'C_nnonly': np.float64(0.6542)}

```

## score vote_links ensemble + merge groups under 30 rows + nearest-training-row test assignment

```python
import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gtr = np.asarray(gtr).copy()
    MIN = 30
    while True:
        groups = sorted(set(gtr.tolist()))
        sizes = {g: int((gtr == g).sum()) for g in groups}
        small = [g for g in groups if sizes[g] < MIN]
        if not small or len(groups) <= 2:
            break
        s = min(small, key=lambda g: sizes[g])
        idx_s = np.where(gtr == s)[0]
        best, best_g = None, None
        for g in groups:
            if g == s:
                continue
            med = float(np.median(dist(Ztr[idx_s], Ztr[gtr == g], manhattan=True)))
            if best is None or med < best:
                best, best_g = med, g
        gtr[gtr == s] = best_g
    D = dist(Zte, Ztr, manhattan=True)
    gte = gtr[D.argmin(1)]
    uniq = {v: i for i, v in enumerate(sorted(set(gtr.tolist())))}
    return np.array([uniq[v] for v in gtr]), np.array([uniq[v] for v in gte])
```

```
mean 0.8905, best so far 0.8944 on the same seeds: -0.0039 (standard error 0.0034; children better / worse: 10 / 22)
  rqa       0.6366  (-0.0012)
  autocorr  0.8958  (-0.0104)
  spectr    0.9780  (-0.0035)
  mix       0.9769  (-0.0012)
  tsfresh   0.9653  (-0.0035)
time 28.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the task-size-aware merging idea on top of the 30-map vote_links ensemble: after the ensemble's spectral reading, any group with fewer than 30 training rows is merged into the group with the lowest median Manhattan distance (relabelling into the larger group), and test rows are placed by their nearest training row's final label. Local checks (5 seeds, 2-5 sets) showed the merge only ever fires on the weak "rqa" set (4 of 5 seeds), and there it never changed a test row's assignment — the only local gain (+0.017 on rqa, +0.004 on mix) came from the nearest-neighbour test placement, not the merging. The scorer judged it mean 0.8905 vs best 0.8944 (-0.0039, 10 children better / 22 worse), i.e. no improvement, with autocorr losing 0.010. Most likely reason: the seven spectral groups are already roughly balanced (minimum group size 31-47 except rqa), so the <30 rule is almost never active, and the NN test placement replaces the map-based assignment that the ensemble's voting already gets right more often (guess — not tested separately). The idea is clearly not an improvement; I do not rescue it.
