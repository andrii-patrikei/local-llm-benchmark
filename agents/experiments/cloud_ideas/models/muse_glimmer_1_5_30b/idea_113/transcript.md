# Merge by weakest conductance, not closeness

After accumulating S, call top_vectors(S, 9) and kmeans(unit_rows(U), 9, seed) instead of 7 clusters. For each pair of the 9 clusters compute conductance as the sum of S between the clusters divided by the smaller cluster's total S volume, then merge the lowest-conductance pair, recompute conductances, and merge the next lowest pair, giving exactly 7 groups. Assign test rows through the same V embedding and the merged centres as in vote_links.

Why: Crawling halves are joined by a strong, high-conductance path and should merge, while cone shuffle and bench jumping are joined by a weak bridge that should remain separate; average closeness alone can merge the wrong pair.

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

## run_python Test highest vs lowest conductance merging on rqa seed 1

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score

def cluster_mode(Ztr, Zte, seed, mode):
    Ztr, Zte = np.clip(Ztr,-2,2), np.clip(Zte,-2,2)
    S,T = np.zeros((len(Ztr),len(Ztr))), np.zeros((len(Zte),len(Ztr)))
    for i in range(20):
        W=train_map(Ztr,1000*seed+i,7,passes=200)
        a,b=dist(Ztr,W).argmin(1), dist(Zte,W).argmin(1)
        C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/20; T+=Q[np.ix_(b,a)]/20
    w,U,d=top_vectors(S,9)
    lab9,cent9=kmeans(unit_rows(U),9,seed)
    # groups as list of member index arrays
    groups=[np.where(lab9==j)[0] for j in range(9)]
    rs=S.sum(1)
    while len(groups)>7:
        best=None
        for ii in range(len(groups)):
            for jj in range(ii+1,len(groups)):
                cut=S[np.ix_(groups[ii],groups[jj])].sum()
                vol=min(rs[groups[ii]].sum(), rs[groups[jj]].sum())
                cond=cut/max(vol,1e-12)
                if best is None or (mode=='high' and cond>best[0]) or (mode=='low' and cond<best[0]):
                    best=(cond,ii,jj)
        _,ii,jj=best
        groups[ii]=np.concatenate([groups[ii],groups[jj]])
        del groups[jj]
    lab=np.empty(len(Ztr),int)
    for gi,g in enumerate(groups): lab[g]=gi
    Uu=unit_rows(U)
    centres=np.stack([Uu[lab==j].mean(0) if (lab==j).any() else cent9[j] for j in range(len(groups))])
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

for mode in ('high','low'):
    t=time.time(); print(mode, score(lambda a,b,s: cluster_mode(a,b,s,mode), sets=("rqa",), seeds=(1,)), 'sec', round(time.time()-t,1), flush=True)

```

```
script: scripts/step01.py
exit code: 0   time: 2.78 s
--- stdout ---
high {'rqa': 0.7893518518518519, 'mean': 0.7893518518518519} sec 1.4
low {'rqa': 0.6435185185185185, 'mean': 0.6435185185185185} sec 1.4

```

## run_python Baseline best on rqa/autocorr seed 1

```python
from movement_lab import score
from best import cluster
print(score(cluster, sets=("rqa","autocorr"), seeds=(1,)))

```

```
script: scripts/step02.py
exit code: 0   time: 2.35 s
--- stdout ---
{'rqa': 0.8055555555555556, 'autocorr': 0.9652777777777778, 'mean': 0.8854166666666667}

```

## run_python Check highest-conductance variant on autocorr seed 1

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score
# reuse implementation by importing? inline copy via exec of previous? simpler duplicate minimal: import from step01? scripts not module. Re-define quickly using same code stored? We'll paste function via reading? Use run from history not available.
# Define again compactly
def cluster_mode(Ztr, Zte, seed, mode='high'):
    Ztr, Zte = np.clip(Ztr,-2,2), np.clip(Zte,-2,2)
    S,T = np.zeros((len(Ztr),len(Ztr))), np.zeros((len(Zte),len(Ztr)))
    for i in range(20):
        W=train_map(Ztr,1000*seed+i,7,passes=200)
        a,b=dist(Ztr,W).argmin(1), dist(Zte,W).argmin(1)
        C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/20; T+=Q[np.ix_(b,a)]/20
    w,U,d=top_vectors(S,9)
    lab9,_=kmeans(unit_rows(U),9,seed)
    groups=[np.where(lab9==j)[0] for j in range(9)]; rs=S.sum(1)
    while len(groups)>7:
        best=None
        for ii in range(len(groups)):
            for jj in range(ii+1,len(groups)):
                cond=S[np.ix_(groups[ii],groups[jj])].sum()/max(min(rs[groups[ii]].sum(),rs[groups[jj]].sum()),1e-12)
                if best is None or cond>best[0]: best=(cond,ii,jj)
        _,ii,jj=best; groups[ii]=np.concatenate([groups[ii],groups[jj]]); del groups[jj]
    lab=np.empty(len(Ztr),int)
    for gi,g in enumerate(groups): lab[g]=gi
    Uu=unit_rows(U); centres=np.stack([Uu[lab==j].mean(0) for j in range(len(groups))])
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)
print('high autocorr', score(lambda a,b,s: cluster_mode(a,b,s), sets=("autocorr",), seeds=(1,)))

```

```
script: scripts/step03.py
exit code: 0   time: 1.42 s
--- stdout ---
high autocorr {'autocorr': 0.9652777777777778, 'mean': 0.9652777777777778}

```

## finish 

```
Done.
```

## Summary

Built the conductance-merge variant of vote_links (20 maps, size 7, passes 200, clip ±2): top_vectors(S,9), kmeans(unit_rows(U),9), then iteratively merge pairs by conductance = inter-cluster S sum / smaller cluster's S volume, recomputing after each merge, and assigning test rows via the same V embedding against merged centres.

On one seed (rqa, seed 1): merging the lowest-conductance pair gave 0.644 vs baseline best 0.806; merging the highest-conductance pair (the direction the rationale actually implies) gave 0.789 on rqa and 0.965 on autocorr (baseline 0.965). So the idea as stated is clearly worse, and the corrected direction is also worse on rqa. I did not run the full scorer, as the single-seed result already shows the change hurts.

Most likely reason (guess, untested): over-splitting to 9 clusters in the spectral embedding then forcing merges by a global conductance criterion merges the wrong pairs — the 9th split is not reliably a duplicate of a real task (e.g. crawling halves), so conductance does not identify which clusters should join.
