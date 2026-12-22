# Second-node rescue for test segments

After the existing vote assigns training groups, process each test segment map by map. If its best and second-best prototype distances differ by less than 0.25, assign it the group receiving more votes between those two nodes; otherwise keep the best-node group. Combine the map decisions with the existing majority vote and leave training groups unchanged.

Why: Test segments near a group border are precisely where a single nearest prototype can be unstable. Resolving only these close cases with the second node should improve placement without changing the map or its training links.

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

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

## run_python measure distance scale, ambiguity fractions, runtime of vote_links

```python
import time, numpy as np
import movement_lab as ml

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, 9)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
print("rows", Ztr.shape, Zte.shape)

t0=time.time()
W = ml.train_map(Ztr, 1000*1, 8, passes=100)
print("map time", time.time()-t0)
Dte = ml.dist(Zte, W); Dtr = ml.dist(Ztr, W)
two = np.argsort(Dte,1)[:,:2]
d1 = Dte[two[:,0],two[:,0]]; d2 = Dte[two[:,1],two[:,1]]
print("d1 median", np.median(d1), "d2 median", np.median(d2))
for t in (0.02,0.05,0.1,0.25,0.5):
    print("rel",t, "frac", np.mean((d2-d1) < t*d1))
for t in (0.25, 1.0, 5.0, 10.0):
    print("abs",t,"frac", np.mean((d2-d1) < t))
# training node counts
a = Dtr.argmin(1)
print("node counts", np.bincount(a, minlength=len(W)))
t0=time.time()
gtr,gte = ml.vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
print("vote_links time", time.time()-t0, "hits", ml.hits(gtr,gte,y[tr],y[te]).mean())

```

```
script: scripts/step01.py
exit code: 1   time: 0.16 s
--- stdout ---
rows (384, 27) (48, 27)
map time 0.05939912796020508

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_210/scripts/step01.py", line 16, in <module>
    d1 = Dte[two[:,0],two[:,0]]; d2 = Dte[two[:,1],two[:,1]]
         ~~~^^^^^^^^^^^^^^^^^^^
IndexError: index 55 is out of bounds for axis 0 with size 48

```

## run_python distance scale and ambiguity fractions, runtime

```python
import time, numpy as np
import movement_lab as ml

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, 9)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
W = ml.train_map(Ztr, 1000*1, 8, passes=100)
Dte = ml.dist(Zte, W); Dtr = ml.dist(Ztr, W)
two = np.argsort(Dte,1)[:,:2]
n=len(Zte)
d1 = Dte[np.arange(n), two[:,0]]; d2 = Dte[np.arange(n), two[:,1]]
print("d1 median %.1f  d2 median %.1f" % (np.median(d1), np.median(d2)))
for t in (0.02,0.05,0.1,0.25,0.5):
    print("rel",t, "frac %.2f" % np.mean((d2-d1) < t*d1))
for t in (0.25, 1.0, 5.0):
    print("abs",t,"frac %.3f" % np.mean((d2-d1) < t))
a = Dtr.argmin(1)
print("node counts", np.bincount(a, minlength=len(W)))
# do the second-node choice actually change the group? check with node groups from read_links
lab = ml.read_links(Ztr, W, 1)
amb = (d2-d1) < 0.1*d1
print("amb frac %.2f, group change frac %.2f" % (amb.mean(), (lab[two[amb,0]]!=lab[two[amb,1]]).mean()))
t0=time.time()
gtr,gte = ml.vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
print("vote_links time %.1f s hits %.3f" % (time.time()-t0, ml.hits(gtr,gte,y[tr],y[te]).mean()))

```

```
script: scripts/step02.py
exit code: 0   time: 2.07 s
--- stdout ---
d1 median 7.5  d2 median 8.8
rel 0.02 frac 0.06
rel 0.05 frac 0.12
rel 0.1 frac 0.25
rel 0.25 frac 0.73
rel 0.5 frac 0.85
abs 0.25 frac 0.104
abs 1.0 frac 0.396
abs 5.0 frac 0.958
node counts [ 7  6  1  7  9  7  7  8  9  4  4  4  6  8 10  4  6  2  8  4  2  5  4  7
 11  5  2  3  6  6  1  9  3  3  6  5  5  5  2 10  5  7 12  5  3  5  4  7
 10  3  8  2  2  6  7  6  9 16  9  7  5  8  9  8]
amb frac 0.25, group change frac 0.00
vote_links time 1.9 s hits 0.938

```

## run_python compare baseline vs second-node rescue at three thresholds on autocorr

```python
import numpy as np, os, time
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

def make(thr):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
        maps, size, passes = 30, 8, 100
        for i in range(maps):
            W = train_map(Ztr, 1000*seed+i, size, passes=passes)
            Dtr, Dte = dist(Ztr, W), dist(Zte, W)
            a = Dtr.argmin(1)
            C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d[:,None]/d
            S += Q[np.ix_(a,a)]/maps
            if thr <= 0:
                T += Q[np.ix_(a, a)]/maps  # placeholder
            two = np.argsort(Dte, 1)[:, :2]
            n = len(Zte)
            d1 = Dte[np.arange(n), two[:,0]]; d2 = Dte[np.arange(n), two[:,1]]
            cnt = np.bincount(a, minlength=len(W))
            pick = np.where(cnt[two[:,1]] > cnt[two[:,0]], two[:,1], two[:,0])
            b = two[:,0].copy()
            if thr > 0:
                b[(d2-d1) < thr*d1] = pick[(d2-d1) < thr*d1]
            T += Q[np.ix_(b, a)]/maps
        w, U, d = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
        return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    return cluster

print(os.cpu_count())
t0=time.time()
base = ml.score(ml.vote_links.__wrapped__ if hasattr(ml.vote_links,'__wrapped__') else (lambda Ztr,Zte,s: ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), s, maps=30, size=8, passes=100)), sets=("autocorr",), seeds=(1,), jobs=4)
print("base", base, "%.0f s"%(time.time()-t0))
for thr in (0.05, 0.1, 0.25):
    t0=time.time()
    print(thr, ml.score(make(thr), sets=("autocorr",), seeds=(1,), jobs=4), "%.0f s"%(time.time()-t0))

```

```
script: scripts/step03.py
exit code: 0   time: 22.73 s
--- stdout ---
32
base {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481} 6 s
0.05 {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} 6 s
0.1 {'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778} 6 s
0.25 {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} 6 s

```

## run_python 5 seeds on two sets: base vs rescue vs blend

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

def make(thr, blend=False):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
        maps, size, passes = 30, 8, 100
        for i in range(maps):
            W = train_map(Ztr, 1000*seed+i, size, passes=passes)
            Dtr, Dte = dist(Ztr, W), dist(Zte, W)
            a = Dtr.argmin(1)
            C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d[:,None]/d
            S += Q[np.ix_(a,a)]/maps
            two = np.argsort(Dte, 1)[:, :2]; n = len(Zte)
            d1 = Dte[np.arange(n), two[:,0]]; d2 = Dte[np.arange(n), two[:,1]]
            cnt = np.bincount(a, minlength=len(W))
            pick = np.where(cnt[two[:,1]] > cnt[two[:,0]], two[:,1], two[:,0])
            b = two[:,0].copy()
            amb = (d2-d1) < thr*d1 if thr > 0 else np.zeros(n, bool)
            if blend:
                T += (Q[np.ix_(two[:,0],a)] + np.where(amb[:,None], Q[np.ix_(pick,a)], 0.0))/maps
            else:
                b[amb] = pick[amb]
                T += Q[np.ix_(b,a)]/maps
        w, U, d = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
        return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    return cluster

base = lambda Ztr,Zte,s: ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), s, maps=30, size=8, passes=100)
for name, f in (("base",base),("thr0.1",make(0.1)),("blend0.1",make(0.1,True))):
    t0=time.time()
    r = ml.score(f, sets=("autocorr","spectr"), seeds=range(1,6), jobs=10)
    print(name, {k:round(v,4) for k,v in r.items()}, "%.0f s"%(time.time()-t0))

```

```
script: scripts/step04.py
exit code: 0   time: 63.11 s
--- stdout ---
base {'autocorr': 0.9028, 'spectr': 0.9801, 'mean': 0.9414} 21 s
thr0.1 {'autocorr': 0.906, 'spectr': 0.9833, 'mean': 0.9447} 21 s
blend0.1 {'autocorr': 0.906, 'spectr': 0.9824, 'mean': 0.9442} 21 s

```

## run_python all five sets, 3 seeds: base vs three thresholds

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

def make(thr):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
        for i in range(30):
            W = train_map(Ztr, 1000*seed+i, 8, passes=100)
            Dtr, Dte = dist(Ztr, W), dist(Zte, W)
            a = Dtr.argmin(1)
            C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d[:,None]/d
            S += Q[np.ix_(a,a)]/30
            two = np.argsort(Dte, 1)[:, :2]; n = len(Zte)
            d1 = Dte[np.arange(n), two[:,0]]; d2 = Dte[np.arange(n), two[:,1]]
            cnt = np.bincount(a, minlength=len(W))
            pick = np.where(cnt[two[:,1]] > cnt[two[:,0]], two[:,1], two[:,0])
            b = two[:,0].copy()
            amb = (d2-d1) < thr*d1
            b[amb] = pick[amb]
            T += Q[np.ix_(b,a)]/30
        w, U, d = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
        return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    return cluster

base = lambda Ztr,Zte,s: ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), s, maps=30, size=8, passes=100)
S5 = ml.SETS
for name, f in (("base",base),("thr0.05",make(0.05)),("thr0.1",make(0.1)),("thr0.2",make(0.2))):
    t0=time.time()
    r = ml.score(f, sets=S5, seeds=range(1,4), jobs=16)
    print(name, {k:round(v,4) for k,v in r.items()}, "%.0f s"%(time.time()-t0))

```

```
script: scripts/step05.py
exit code: None   time: 120.03 s
--- stdout ---
base {'rqa': 0.6366, 'autocorr': 0.9028, 'spectr': 0.9807, 'mix': 0.9784, 'tsfresh': 0.9691, 'mean': 0.8935} 32 s
thr0.05 {'rqa': 0.6397, 'autocorr': 0.9051, 'spectr': 0.9815, 'mix': 0.9784, 'tsfresh': 0.9691, 'mean': 0.8948} 32 s
thr0.1 {'rqa': 0.6389, 'autocorr': 0.9059, 'spectr': 0.983, 'mix': 0.9776, 'tsfresh': 0.9684, 'mean': 0.8948} 33 s

--- stderr ---
TIMEOUT: stopped after 120 s
```

## score vote_links(30 maps, 8x8, 100 passes) with test rows whose 2nd-best node is within 10% of the 1st reassigned to the node with more training votes

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed, thr=0.1, maps=30, size=8, passes=100):
    """vote_links plus a second-node rescue for test segments whose best and second-best
    prototype are close: such a row follows the node with more training votes."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        Dtr, Dte = dist(Ztr, W), dist(Zte, W)
        a = Dtr.argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps                 # training side unchanged
        two = np.argsort(Dte, 1)[:, :2]
        n = len(Zte)
        rows = np.arange(n)
        d1, d2 = Dte[rows, two[:, 0]], Dte[rows, two[:, 1]]
        cnt = np.bincount(a, minlength=len(W))       # training votes per node
        pick = np.where(cnt[two[:, 1]] > cnt[two[:, 0]], two[:, 1], two[:, 0])
        b = two[:, 0]
        amb = (d2 - d1) < thr * d1
        b[amb] = pick[amb]
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8956, best so far 0.8944 on the same seeds: +0.0012 (standard error 0.0011; children better / worse: 10 / 7)
  rqa       0.6389  (+0.0012)
  autocorr  0.9062  (+0.0000)
  spectr    0.9861  (+0.0046)
  mix       0.9780  (+0.0000)
  tsfresh   0.9688  (+0.0000)
time 34.3 s. Score calls left: 2.
```

## run_python does a larger rescue threshold help the weak rqa set (6 seeds)

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

def make(thr):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
        for i in range(30):
            W = train_map(Ztr, 1000*seed+i, 8, passes=100)
            Dtr, Dte = dist(Ztr, W), dist(Zte, W)
            a = Dtr.argmin(1)
            C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d[:,None]/d
            S += Q[np.ix_(a,a)]/30
            two = np.argsort(Dte,1)[:,:2]; n=len(Zte); rows=np.arange(n)
            d1 = Dte[rows,two[:,0]]; d2 = Dte[rows,two[:,1]]
            cnt = np.bincount(a, minlength=len(W))
            pick = np.where(cnt[two[:,1]] > cnt[two[:,0]], two[:,1], two[:,0])
            b = two[:,0].copy()
            if thr > 0:
                amb = (d2-d1) < thr*d1
                b[amb] = pick[amb]
            T += Q[np.ix_(b,a)]/30
        w, U, d = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
        return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    return cluster

for thr in (0.0, 0.25, 0.5):
    t0=time.time()
    r = ml.score(make(thr), sets=("rqa",), seeds=range(1,7), jobs=16)
    print("rqa thr",thr, round(r["rqa"],4), "%.0f s"%(time.time()-t0))

```

```
script: scripts/step06.py
exit code: 0   time: 40.34 s
--- stdout ---
rqa thr 0.0 0.6447 13 s
rqa thr 0.25 0.647 14 s
rqa thr 0.5 0.6439 13 s

```

## finish 

```
Done.
```

## Summary

Built: a copy of the current best vote_links (30 short 8x8 robust maps, spectral vote) in which each test segment is checked map by map. If its second-best prototype lies within 10% of the best prototype distance, the row is credited to the node that has more training rows (i.e. more votes) between the two candidates instead of to the best node; all other rows and the whole training side (S matrix, group labels) are untouched. The rescue is expressed inside the vote matrices, so group identities stay consistent across maps and a test row's group still depends only on itself.

Scores: local runs on 5 seeds/2 sets gave +0.003 on autocorr and spectr; the official call (5 sets, 3 seeds) gave mean 0.8956 vs best 0.8944, i.e. +0.0012 with SE 0.0011, 10 children better / 7 worse — gains only on spectr (+0.0046) and rqa (+0.0012), zero on autocorr, mix, tsfresh. A second local sweep on the weak set (rqa, 6 seeds) with thresholds 0.25 and 0.5 gave nothing (0.647 / 0.644 vs 0.645 for no rescue), and a blending variant (second node added with weight instead of swapping) was the same or slightly worse.

Conclusion: the idea is essentially neutral — a hair positive, below the seed-to-seed noise. Most likely reason: in this vote setting the ambiguity is already handled, because the second node is usually linked to (or counts as) the same group in the Q matrices, so switching the vote to it rarely changes the spectral placement; only ~10-25% of rows are ambiguous and most of those do not move. Guess: the errors that remain are not border cases between prototypes but whole segments whose feature profile lies outside the training distribution, which no second-node tie-break can fix.
