# Use runner-up node as context

In each vote_links map, compute the two nearest nodes for every row, a and b, from dist(Ztr, W) and dist(Zte, W). Replace the contribution Q[np.ix_(a, a)] to S and T by Q[np.ix_(a, a)] + 0.5 * Q[np.ix_(b, b)] + 0.5 * Q[np.ix_(a, b)] for training-training pairs and Q[np.ix_(b, a)] + 0.5 * Q[np.ix_(b_test, b)] + 0.5 * Q[np.ix_(a_test, b)] for test-training pairs, keeping the same averaging over maps and the same spectral step.

Why: Segments with the same best node but different second-best nodes are false friends: cone shuffle and bench jumping, and the two crawling halves, may share a winner but differ in the node they almost choose, so runner-up context should separate them.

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

## run_python Compare baseline vs runner-up on rqa seed 1

```python
import numpy as np, time
from movement_lab import vote_links, train_map, links, top_vectors, kmeans, unit_rows, dist, GROUPS, score

def runner_up(Ztr, Zte, seed, maps=20, size=7, passes=200):
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        two_tr = np.argsort(dist(Ztr, W), axis=1)[:, :2]
        two_te = np.argsort(dist(Zte, W), axis=1)[:, :2]
        a, b = two_tr[:,0], two_tr[:,1]
        ate, bte = two_te[:,0], two_te[:,1]
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += (Q[np.ix_(a,a)] + 0.5*Q[np.ix_(b,b)] + 0.25*Q[np.ix_(a,b)] + 0.25*Q[np.ix_(b,a)]) / maps
        T += (Q[np.ix_(ate,a)] + 0.5*Q[np.ix_(bte,b)] + 0.25*Q[np.ix_(ate,b)] + 0.25*Q[np.ix_(bte,a)]) / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None])**2).sum(2).argmin(1)

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr,-2,2), np.clip(Zte,-2,2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

def new(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr,-2,2), np.clip(Zte,-2,2)
    return runner_up(Ztr, Zte, seed)

for name, fn in [("base", base), ("runner_up", new)]:
    t0=time.time(); print(name, score(fn, sets=("rqa",), seeds=(1,)), "time", round(time.time()-t0,1), flush=True)

```

```
script: scripts/step01.py
exit code: 0   time: 3.05 s
--- stdout ---
base {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556} time 1.3
runner_up {'rqa': 0.8101851851851852, 'mean': 0.8101851851851852} time 1.7

```

## run_python Compare symmetric vs literal runner-up on rqa+autocorr seed 1

```python
import numpy as np, time
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, GROUPS, score

def make(mode):
    def fn(Ztr, Zte, seed, maps=20, size=7, passes=200):
        S=np.zeros((len(Ztr),len(Ztr))); T=np.zeros((len(Zte),len(Ztr)))
        for i in range(maps):
            W=train_map(Ztr,1000*seed+i,size,passes=passes)
            tr=np.argsort(dist(Ztr,W),axis=1)[:,:2]; te=np.argsort(dist(Zte,W),axis=1)[:,:2]
            a,b=tr[:,0],tr[:,1]; ate,bte=te[:,0],te[:,1]
            C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
            d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
            if mode=="sym":
                S+=(Q[np.ix_(a,a)]+0.5*Q[np.ix_(b,b)]+0.25*Q[np.ix_(a,b)]+0.25*Q[np.ix_(b,a)])/maps
                T+=(Q[np.ix_(ate,a)]+0.5*Q[np.ix_(bte,b)]+0.25*Q[np.ix_(ate,b)]+0.25*Q[np.ix_(bte,a)])/maps
            else:
                S+=(Q[np.ix_(a,a)]+0.5*Q[np.ix_(b,b)]+0.5*Q[np.ix_(a,b)])/maps
                T+=(Q[np.ix_(ate,a)]+0.5*Q[np.ix_(bte,b)]+0.5*Q[np.ix_(ate,b)])/maps
        w,U,d=top_vectors(S,GROUPS); lab,centres=kmeans(unit_rows(U),GROUPS,seed)
        V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
        return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    return fn

for mode in ["sym","literal"]:
    fn0=make(mode)
    def fn(Ztr,Zte,seed,fn0=fn0):
        return fn0(np.clip(Ztr,-2,2),np.clip(Zte,-2,2),seed)
    print(mode, score(fn, sets=("rqa","autocorr"), seeds=(1,)), flush=True)

```

```
script: scripts/step02.py
exit code: 0   time: 5.94 s
--- stdout ---
sym {'rqa': 0.8101851851851852, 'autocorr': 0.9652777777777778, 'mean': 0.8877314814814815}
literal {'rqa': 0.8101851851851852, 'autocorr': 0.9652777777777778, 'mean': 0.8877314814814815}

```

## score Runner-up node context in vote_links, symmetric cross terms

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        two_tr = np.argsort(dist(Ztr, W), axis=1)[:, :2]
        two_te = np.argsort(dist(Zte, W), axis=1)[:, :2]
        a, b = two_tr[:, 0], two_tr[:, 1]
        a_te, b_te = two_te[:, 0], two_te[:, 1]
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        # Runner-up context: best-best, runner-up-runner-up (0.5), and the two
        # best/runner-up crosses (0.25 each, keeping S symmetric).
        S += (Q[np.ix_(a, a)] + 0.5 * Q[np.ix_(b, b)]
               + 0.25 * Q[np.ix_(a, b)] + 0.25 * Q[np.ix_(b, a)]) / maps
        T += (Q[np.ix_(a_te, a)] + 0.5 * Q[np.ix_(b_te, b)]
               + 0.25 * Q[np.ix_(a_te, b)] + 0.25 * Q[np.ix_(b_te, a)]) / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8872, best so far 0.8872 on the same seeds: +0.0000 (standard error 0.0025; children better / worse: 9 / 10)
  rqa       0.8090  (-0.0017)
  autocorr  0.9653  (+0.0017)
time 2.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the runner-up-context variant of vote_links (20 maps, size 7, passes 200): each map's similarity contributions used best-best plus 0.5 runner-up-runner-up and 0.25 each best/runner-up cross, keeping S symmetric and the same spectral/k-means step. Full scorer: mean 0.8872, identical to best (rqa 0.8090, -0.0017; autocorr 0.9653, +0.0017). The idea does not win. Likely reason (guess): runner-up links are already largely captured by the links matrix C, so adding runner-up node pairs adds little new separation.
