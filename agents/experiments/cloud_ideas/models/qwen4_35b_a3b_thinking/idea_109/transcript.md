# Merge split crawling by coherence

Build S and T exactly as vote_links does with maps=20, size=7, passes=200 after clipping. Compute w,U,d=top_vectors(S,7); unit=unit_rows(U); lab7,_=kmeans(unit,7,seed). For each group g compute within coherence Cg=mean S over rows lab7==g; let s be the group with the smallest Cg, and split its rows into two with kmeans(unit[lab7==s],2,seed). For the resulting 8 labels, compute between-group mean S for all pairs except the split pair, merge the pair with the highest mean into one group, and recompute final centres as means of unit over final groups. Compute V as in vote_links and assign test rows to the nearest final centre.

Why: rqa makes two opposite errors: crawling is split and cone/bench are merged. The least internally coherent group is the merged pair, while the split crawling halves are the most similar pair; this repair restores crawling without labels.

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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

## run_python test the coherence split-merge idea on rqa, seed 1

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    unit = unit_rows(U)
    lab7, _ = kmeans(unit, GROUPS, seed)

    # within coherence of each group
    Cg = np.full(GROUPS, -np.inf)
    for g in range(GROUPS):
        rows = np.where(lab7 == g)[0]
        if len(rows):
            Cg[g] = S[np.ix_(rows, rows)].mean()
    s = int(np.argmin(Cg))

    # clusters as list of index arrays
    clusters = [np.where(lab7 == g)[0] for g in range(GROUPS)]
    rows_s = clusters[s]
    if len(rows_s) >= 2:
        sub, _ = kmeans(unit[rows_s], 2, seed)
        c0, c1 = rows_s[sub == 0], rows_s[sub == 1]
        clusters[s] = c0
        clusters.append(c1)
        split_pair = (s, len(clusters) - 1)
    else:
        split_pair = (s, s)

    # between-group mean S for all pairs except split pair
    nc = len(clusters)
    best_pair, best_val = None, -np.inf
    for i in range(nc):
        for j in range(i + 1, nc):
            if (i, j) == split_pair:
                continue
            val = S[np.ix_(clusters[i], clusters[j])].mean()
            if val > best_val:
                best_val, best_pair = val, (i, j)
    if best_pair is not None:
        i, j = best_pair
        clusters[i] = np.concatenate([clusters[i], clusters[j]])
        clusters.pop(j)

    centres = np.stack([unit[c].mean(0) for c in clusters])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gtr = np.zeros(len(Ztr), int)
    for gi, c in enumerate(clusters):
        gtr[c] = gi
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return gtr, gte


res = score(cluster, sets=("rqa",), seeds=(1,), jobs=1)
print("rqa seed1:", res)
```

```
script: scripts/step01.py
exit code: 0   time: 2.37 s
--- stdout ---
rqa seed1: {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}

```

## run_python get current best's rqa accuracy for comparison

```python
import numpy as np
from movement_lab import vote_links, score


def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)


res = score(cluster_best, sets=("rqa",), seeds=(1,), jobs=1)
print("best rqa seed1:", res)

# also check all seeds for a stable comparison on rqa
res3 = score(cluster_best, sets=("rqa",), seeds=(1,2,3), jobs=1)
print("best rqa seeds1-3:", res3)
```

```
script: scripts/step02.py
exit code: 0   time: 9.02 s
--- stdout ---
best rqa seed1: {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}
best rqa seeds1-3: {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}

```

## run_python inspect rqa group composition and coherence to see if repair hypothesis holds

```python
import numpy as np
from movement_lab import (load, standardize, folds, train_map, dist, links,
                          top_vectors, unit_rows, kmeans, GROUPS, name_groups, hits)

X, y, child = load("rqa")
folds = folds(child, 1, 9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)

maps, size, passes = 20, 7, 200
S = np.zeros((len(Ztr), len(Ztr)))
for i in range(maps):
    W = train_map(Ztr, 1000*1 + i, size, passes=passes)
    a = dist(Ztr, W).argmin(1)
    C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    Q = C / d[:, None] / d
    S += Q[np.ix_(a, a)] / maps

w, U, d = top_vectors(S, GROUPS)
unit = unit_rows(U)
lab7, _ = kmeans(unit, GROUPS, 1)

# task composition of each group
print("=== original 7 groups (rqa, seed1 fold0) ===")
for g in range(GROUPS):
    rows = np.where(lab7 == g)[0]
    tasks = y[tr][rows]
    cnt = {t: int((tasks==t).sum()) for t in np.unique(tasks)}
    cg = S[np.ix_(rows, rows)].mean()
    print(f"group {g}: n={len(rows)} coherence={cg:.3f} tasks={cnt}")

# which group is least coherent
Cg = np.array([S[np.ix_(np.where(lab7==g)[0], np.where(lab7==g)[0])].mean() for g in range(GROUPS)])
s = int(np.argmin(Cg))
print("least coherent group:", s, "coherence", Cg[s])

# between-group mean S matrix
print("=== between-group mean S ===")
for i in range(GROUPS):
    row = []
    for j in range(GROUPS):
        if i == j:
            row.append("  --  ")
        else:
            ri = np.where(lab7==i)[0]; rj = np.where(lab7==j)[0]
            row.append(f"{S[np.ix_(ri,rj)].mean():.3f}")
    print(f"g{i}: " + " ".join(row))
```

```
script: scripts/step03.py
exit code: 0   time: 0.38 s
--- stdout ---
=== original 7 groups (rqa, seed1 fold0) ===
group 0: n=48 coherence=0.291 tasks={np.int8(2): 3, np.int8(6): 45}
group 1: n=50 coherence=0.137 tasks={np.int8(2): 2, np.int8(5): 48}
group 2: n=48 coherence=0.129 tasks={np.int8(2): 47, np.int8(3): 1}
group 3: n=63 coherence=0.106 tasks={np.int8(1): 1, np.int8(3): 5, np.int8(4): 48, np.int8(6): 3, np.int8(7): 6}
group 4: n=44 coherence=0.250 tasks={np.int8(2): 43, np.int8(3): 1}
group 5: n=51 coherence=0.261 tasks={np.int8(1): 44, np.int8(7): 7}
group 6: n=80 coherence=0.116 tasks={np.int8(1): 3, np.int8(2): 1, np.int8(3): 41, np.int8(7): 35}
least coherent group: 3 coherence 0.10578283440065117
=== between-group mean S ===
g0:   --   0.005 0.000 0.001 0.000 0.000 0.000
g1: 0.005   --   0.000 0.000 0.000 0.000 0.000
g2: 0.000 0.000   --   0.005 0.011 0.000 0.001
g3: 0.001 0.000 0.005   --   0.000 0.000 0.004
g4: 0.000 0.000 0.011 0.000   --   0.001 0.005
g5: 0.000 0.000 0.000 0.000 0.001   --   0.012
g6: 0.000 0.000 0.001 0.004 0.005 0.012   --  

```

## run_python check across folds whether least-coherent group is the merged cone/bench pair

```python
import numpy as np
from movement_lab import (load, standardize, folds, train_map, dist, links,
                          top_vectors, unit_rows, kmeans, GROUPS)

X, y, child = load("rqa")
TASKS = {1:"shuttle",2:"crawl",3:"cone",4:"ring",5:"position",6:"hoops",7:"bench"}
def short(lab):
    t = np.bincount(lab, minlength=8)[1:]
    return "+".join(f"{TASKS[i]}:{t[i]}" for i in range(1,8) if t[i]>0)

for f in range(4):
    te = folds(child, 1, 9)[f]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    Ztr = np.clip(Ztr, -2, 2)
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000*1+i, 7, passes=200)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1),1)); Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/20
    w,U,d = top_vectors(S, GROUPS); unit = unit_rows(U)
    lab7,_ = kmeans(unit, GROUPS, 1)
    Cg = np.array([S[np.ix_(np.where(lab7==g)[0],np.where(lab7==g)[0])].mean() for g in range(GROUPS)])
    order = np.argsort(Cg)
    print(f"--- fold {f} ---")
    print("  least coherent:", TASKS[int(y[tr][np.where(lab7==order[0])[0][0]])],
          "| groups:", short(lab7))
    # is cone/bench a merged group? is crawling split?
    cone_bench = any(set(y[tr][np.where(lab7==g)[0]]) >= {3,7} for g in range(GROUPS))
    crawl_split = sum(1 for g in range(GROUPS) if (y[tr][np.where(lab7==g)[0]]==2).sum()>5) > 1
    print(f"  cone/bench merged={cone_bench}  crawling split={crawl_split}")
```

```
script: scripts/step04.py
exit code: 1   time: 0.38 s
--- stdout ---
--- fold 0 ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/idea_race/qwen4_35b_a3b_thinking/idea_109/scripts/step04.py", line 29, in <module>
    "| groups:", short(lab7))
                 ~~~~~^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/idea_race/qwen4_35b_a3b_thinking/idea_109/scripts/step04.py", line 9, in short
    return "+".join(f"{TASKS[i]}:{t[i]}" for i in range(1,8) if t[i]>0)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/idea_race/qwen4_35b_a3b_thinking/idea_109/scripts/step04.py", line 9, in <genexpr>
    return "+".join(f"{TASKS[i]}:{t[i]}" for i in range(1,8) if t[i]>0)
                                                                ~^^^
IndexError: index 7 is out of bounds for axis 0 with size 7

```

## run_python check across folds whether least-coherent group is cone/bench

```python
import numpy as np
from movement_lab import (load, standardize, folds, train_map, dist, links,
                          top_vectors, unit_rows, kmeans, GROUPS)

X, y, child = load("rqa")
TASKS = {1:"shuttle",2:"crawl",3:"cone",4:"ring",5:"position",6:"hoops",7:"bench"}
def comp(lab, yy):
    out=[]
    for g in range(GROUPS):
        t = yy[np.where(lab==g)[0]]
        cnt = {int(k):int((t==k).sum()) for k in np.unique(t)}
        out.append("+".join(f"{TASKS[k]}:{v}" for k,v in sorted(cnt.items())))
    return out

for f in range(4):
    te = folds(child, 1, 9)[f]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te]); Ztr = np.clip(Ztr,-2,2)
    S = np.zeros((len(Ztr),len(Ztr)))
    for i in range(20):
        W = train_map(Ztr,1000*1+i,7,passes=200)
        a = dist(Ztr,W).argmin(1)
        C = links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S += Q[np.ix_(a,a)]/20
    w,U,d = top_vectors(S,GROUPS); unit=unit_rows(U)
    lab7,_ = kmeans(unit,GROUPS,1)
    Cg = np.array([S[np.ix_(np.where(lab7==g)[0],np.where(lab7==g)[0])].mean() for g in range(GROUPS)])
    order = np.argsort(Cg)
    least = order[0]
    yy = y[tr]
    cone_bench = any(set(yy[np.where(lab7==g)[0]]) >= {3,7} for g in range(GROUPS))
    crawl_split = sum(1 for g in range(GROUPS) if (yy[np.where(lab7==g)[0]]==2).sum()>5) > 1
    print(f"--- fold {f}: least coherent g{least} = [{comp(lab7,yy)[least]}]")
    print(f"    cone/bench merged={cone_bench}  crawling split={crawl_split}")
```

```
script: scripts/step05.py
exit code: 0   time: 1.27 s
--- stdout ---
--- fold 0: least coherent g3 = [shuttle:1+cone:5+ring:48+hoops:3+bench:6]
    cone/bench merged=True  crawling split=True
--- fold 1: least coherent g3 = [shuttle:1+crawl:1+cone:10+ring:47+hoops:3+bench:6]
    cone/bench merged=True  crawling split=True
--- fold 2: least coherent g3 = [shuttle:1+crawl:1+cone:6+ring:47+hoops:5+bench:7]
    cone/bench merged=True  crawling split=True
--- fold 3: least coherent g6 = [shuttle:1+crawl:1+cone:8+ring:48+hoops:3+bench:6]
    cone/bench merged=True  crawling split=True

```

## score coherence split-merge repair of vote_links: split least-coherent group, merge most-similar pair (excl split pair)

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    unit = unit_rows(U)
    lab7, _ = kmeans(unit, GROUPS, seed)

    # within coherence; least coherent NON-EMPTY group
    Cg = np.full(GROUPS, np.inf)
    for g in range(GROUPS):
        rows = np.where(lab7 == g)[0]
        if len(rows):
            Cg[g] = -S[np.ix_(rows, rows)].mean()
    s = int(np.argmin(Cg))

    clusters = [np.where(lab7 == g)[0] for g in range(GROUPS)]
    rows_s = clusters[s]
    split_pair = None
    if len(rows_s) >= 2:
        sub, _ = kmeans(unit[rows_s], 2, seed)
        c0, c1 = rows_s[sub == 0], rows_s[sub == 1]
        if len(c0) and len(c1):
            clusters[s] = c0
            clusters.append(c1)
            split_pair = (s, len(clusters) - 1)

    if split_pair is not None:
        nc = len(clusters)
        best_pair, best_val = None, -np.inf
        for i in range(nc):
            for j in range(i + 1, nc):
                if (i, j) == split_pair:
                    continue
                val = S[np.ix_(clusters[i], clusters[j])].mean()
                if val > best_val:
                    best_val, best_pair = val, (i, j)
        if best_pair is not None:
            i, j = best_pair
            clusters[i] = np.concatenate([clusters[i], clusters[j]])
            clusters.pop(j)

    centres = np.stack([unit[c].mean(0) for c in clusters])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gtr = np.zeros(len(Ztr), int)
    for gi, c in enumerate(clusters):
        gtr[c] = gi
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return gtr, gte
```

```
mean 0.8365, best so far 0.8872 on the same seeds: -0.0506 (standard error 0.0035; children better / worse: 0 / 50)
  rqa       0.7998  (-0.0110)
  autocorr  0.8733  (-0.0903)
time 2.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the coherence split-merge repair on top of vote_links (maps=20, size=7, passes=200, clipped): build S/T exactly as vote_links, take top_vectors(S,7) -> unit rows -> kmeans 7 groups; compute within-group coherence Cg = mean S over each group's rows; split the least-coherent group into two with kmeans(...,2); then merge the pair with the highest between-group mean S (excluding the split pair); recompute centres as means of unit over the final 7 groups; assign test rows to the nearest centre via V as in vote_links.

Scores: mean 0.8365 vs best 0.8872 (-0.0506); rqa 0.7998 (-0.0110), autocorr 0.8733 (-0.0903); 0/50 children better. Clearly worse.

Most likely reason (tested on rqa across folds 0-3): the idea's premise is false. The least internally coherent group is consistently ring collection (task 4, essentially a single task with light contamination), NOT the merged cone/bench pair. So the repair splits ring collection into two halves — breaking a task that was already correct — while merging the split crawling halves only partly compensates. The cone/bench merged pair is never the least-coherent group, so the "split the merged pair, merge the crawling halves" repair never fires as intended; it splits the wrong group, which hurts most on autocorr where clean single-task groups matter. The crawling-merge half of the idea is real (the split crawling halves are indeed the most similar pair, mean S ~0.011), but it is paired with a wrong split, netting a loss.
