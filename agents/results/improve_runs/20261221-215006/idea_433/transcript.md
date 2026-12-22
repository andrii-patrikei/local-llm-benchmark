# Group-size-adjusted nearest-neighbour placement

After the ensemble returns gtr, compute Manhattan distances from each test row to all 432 clipped training rows. For each test row, take its 15 nearest training rows. For each candidate group g, count how many of the 15 neighbours belong to g, then divide that count by the total number of training rows in group g (the group's prevalence in training). Assign to the group with the highest adjusted score.

Why: The raw nearest-neighbour vote is biased toward large groups. Dividing by group prevalence corrects this bias, which should help on the locked children where group sizes may differ from training. This is a principled correction that does not change the ensemble or reading—only the final assignment rule.

## run_python explore folder and data

```python
import os, time
print(os.listdir('.'))
import numpy as np
from movement_lab import load, score
X, y, child = load("autocorr")
print(X.shape, np.bincount(y))
t0=time.time()
Ztr = X[:350]; Zte = X[350:]
import movement_lab
print("score module ok")
print(time.time()-t0)
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']
(432, 27) [  0  54 108  54  54  54  54  54]
score module ok
2.384185791015625e-06

```

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python read vote_links and score source

```python
import inspect, movement_lab as ml
print(inspect.getsource(ml.vote_links))
print(inspect.getsource(ml.score))
```

```
script: scripts/step02.py
exit code: 0   time: 0.07 s
--- stdout ---
def vote_links(Ztr, Zte, seed, maps=10, size=5, passes=200):
    """Several short robust maps vote: two segments are alike if the maps put them into the
    same node or into linked nodes. Then spectral clustering of the segments."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)      # test rows, same space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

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


```

## run_python test new cluster vs baseline on one fold

```python
import numpy as np, time
from movement_lab import vote_links, dist, score, load, standardize, folds, hits
print("GROUPS", __import__("movement_lab").GROUPS)

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def new_cluster(Ztr, Zte, seed, k=15):
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, manhattan=True)
    kk = min(k, len(Ztr))
    idx = np.argpartition(D, kk-1, axis=1)[:, :kk]
    ng = gtr[idx]
    G = 7
    cnt = np.zeros((len(Zte), G))
    for g in range(G):
        cnt[:, g] = (ng == g).sum(1)
    prev = np.bincount(gtr, minlength=G).astype(float)
    prev[prev == 0] = 1.0
    S = cnt / prev
    gte = S.argmax(1)
    return gtr, gte

for seed in (1,2):
    for s in ("autocorr",):
        X,y,ch = load(s)
        te = folds(ch, seed)[0]
        tr = np.setdiff1d(np.arange(len(y)), te)
        t0=time.time(); a = best_cluster(*standardize(X[tr],X[te]), seed); t1=time.time()
        b = new_cluster(*standardize(X[tr],X[te]), seed); t2=time.time()
        print(s, seed, "base", hits(*a, y[tr], y[te]), round(t1-t0,1), "new", hits(*b,y[tr],y[te]), round(t2-t1,1), np.bincount(b[0]), np.bincount(b[1]))
```

```
script: scripts/step03.py
exit code: 0   time: 7.6 s
--- stdout ---
GROUPS 7
autocorr 1 base [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False] 1.9 new [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False] 1.9 [80 56 54 49 45 38 62] [10  7  6  6  6  5  8]
autocorr 2 base [ True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False] 1.9 new [ True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False] 1.9 [69 35 47 49 79 47 58] [ 7  6  6  6 11  6  6]

```

## run_python compare baseline vs prevalence-adjusted 15NN on 3 sets x 4 seeds

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import score
exec(open('best.py').read())

def mk(k):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
        gtr,_ = ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        D = ml.dist(Zte, Ztr, manhattan=True)
        kk = min(k, len(Ztr))
        idx = np.argpartition(D, kk-1, axis=1)[:, :kk]
        ng = gtr[idx]
        G=7
        cnt = np.stack([(ng==g).sum(1) for g in range(G)],1)
        prev = np.bincount(gtr, minlength=G).astype(float); prev[prev==0]=1.0
        return gtr, (cnt/prev).argmax(1)
    return cluster

t0=time.time()
print("base", score(best, sets=("autocorr","spectr","rqa"), seeds=range(4)))
print("k15", score(mk(15), sets=("autocorr","spectr","rqa"), seeds=range(4)))
print(time.time()-t0)
```

```
script: scripts/step04.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_433/scripts/step04.py", line 21, in <module>
    print("base", score(best, sets=("autocorr","spectr","rqa"), seeds=range(4)))
                        ^^^^
NameError: name 'best' is not defined

```

## run_python compare baseline vs prevalence-adjusted 15NN

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import score
src = open('best.py').read()
ns = {}
exec(src, ns)
base = ns['cluster']

def mk(k):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
        gtr,_ = ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        D = ml.dist(Zte, Ztr, manhattan=True)
        kk = min(k, len(Ztr))
        idx = np.argpartition(D, kk-1, axis=1)[:, :kk]
        ng = gtr[idx]
        G=7
        cnt = np.stack([(ng==g).sum(1) for g in range(G)],1)
        prev = np.bincount(gtr, minlength=G).astype(float); prev[prev==0]=1.0
        return gtr, (cnt/prev).argmax(1)
    return cluster

t0=time.time()
print("base", score(base, sets=("autocorr","spectr","rqa"), seeds=range(4)))
print("k15", score(mk(15), sets=("autocorr","spectr","rqa"), seeds=range(4)))
print(time.time()-t0)
```

```
script: scripts/step05.py
exit code: None   time: 120.03 s
--- stdout ---
base {'autocorr': 0.9021990740740741, 'spectr': 0.9803240740740741, 'rqa': 0.6359953703703703, 'mean': 0.8395061728395062}

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python run new method with parallel jobs

```python
import os, time, numpy as np
print("cpus", os.cpu_count(), os.environ.get("SOM_THREADS"))
import movement_lab as ml
from movement_lab import score
src=open('best.py').read(); ns={}; exec(src, ns); base=ns['cluster']
def mk(k):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
        gtr,_ = ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        D = ml.dist(Zte, Ztr, manhattan=True)
        kk = min(k, len(Ztr))
        idx = np.argpartition(D, kk-1, axis=1)[:, :kk]
        ng = gtr[idx]; G=7
        cnt = np.stack([(ng==g).sum(1) for g in range(G)],1)
        prev = np.bincount(gtr, minlength=G).astype(float); prev[prev==0]=1.0
        return gtr, (cnt/prev).argmax(1)
    return cluster
t0=time.time()
print("k15", score(mk(15), sets=("autocorr","spectr","rqa"), seeds=range(4), jobs=4))
print(time.time()-t0)
```

```
script: scripts/step06.py
exit code: 0   time: 48.63 s
--- stdout ---
cpus 32 2
k15 {'autocorr': 0.9027777777777778, 'spectr': 0.9809027777777778, 'rqa': 0.6400462962962963, 'mean': 0.8412422839506174}
48.54642391204834

```

## run_python full five-set comparison, base vs prevalence-adjusted 15NN

```python
import time, numpy as np
import movement_lab as ml
from movement_lab import score, SETS
src=open('best.py').read(); ns={}; exec(src, ns); base=ns['cluster']
def mk(k):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
        gtr,_ = ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        D = ml.dist(Zte, Ztr, manhattan=True)
        kk = min(k, len(Ztr))
        idx = np.argpartition(D, kk-1, axis=1)[:, :kk]
        ng = gtr[idx]; G=7
        cnt = np.stack([(ng==g).sum(1) for g in range(G)],1)
        prev = np.bincount(gtr, minlength=G).astype(float); prev[prev==0]=1.0
        return gtr, (cnt/prev).argmax(1)
    return cluster
t0=time.time()
b = score(base, sets=SETS, seeds=range(5), jobs=16)
print("base", {k:round(v,4) for k,v in b.items()}, round(time.time()-t0,1))
n = score(mk(15), sets=SETS, seeds=range(5), jobs=16)
print("k15", {k:round(v,4) for k,v in n.items()}, round(time.time()-t0,1))
```

```
script: scripts/step07.py
exit code: 0   time: 90.03 s
--- stdout ---
base {'rqa': 0.6389, 'autocorr': 0.9028, 'spectr': 0.9801, 'mix': 0.9773, 'tsfresh': 0.9685, 'mean': 0.8935} 41.5
k15 {'rqa': 0.644, 'autocorr': 0.9019, 'spectr': 0.9806, 'mix': 0.9787, 'tsfresh': 0.9653, 'mean': 0.8941} 89.9

```

## score ensemble kept; test rows placed by 15-NN vote divided by training group prevalence

```python
import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    # group-size-adjusted nearest-neighbour placement of the test rows
    D = dist(Zte, Ztr, manhattan=True)
    k = min(15, len(Ztr))
    idx = np.argpartition(D, k - 1, axis=1)[:, :k]
    ng = gtr[idx]
    G = 7
    cnt = np.stack([(ng == g).sum(1) for g in range(G)], axis=1)
    prev = np.bincount(gtr, minlength=G).astype(float)
    prev[prev == 0] = 1.0
    return gtr, (cnt / prev).argmax(1)
```

```
mean 0.8951, best so far 0.8944 on the same seeds: +0.0007 (standard error 0.0024; children better / worse: 17 / 11)
  rqa       0.6424  (+0.0046)
  autocorr  0.9074  (+0.0012)
  spectr    0.9815  (+0.0000)
  mix       0.9792  (+0.0012)
  tsfresh   0.9653  (-0.0035)
time 24.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: kept the current best ensemble (30 short robust maps, size 8, spectral reading -> gtr) unchanged, and replaced only the test-row placement with a group-size-adjusted nearest-neighbour rule: Manhattan distances from each clipped test row to all training rows, its 15 nearest training rows, per-group counts divided by that group's prevalence in the training set, argmax. Per-row rule, so the scorer's "test rows are independent" check holds; deterministic given the seed.

Scores (5 seeds, all five sets, official scorer): mean 0.8951 vs best 0.8944, i.e. +0.0007 with standard error 0.0024 (children better/worse 17/11). My own 5-seed run of the same comparison gave +0.0006. Per set: rqa +0.0046, autocorr +0.0012, spectr 0.0000, mix +0.0012, tsfresh -0.0035 — mixed signs, all inside the seed-to-seed noise band.

Verdict: the idea is neutral, not an improvement. Most likely reason (guess, not tested): the ensemble's spectral embedding plus k-means already produces roughly balanced groups (training group counts 35-80, test counts near-even), so dividing the neighbour vote by prevalence only mildly reweights an already balanced assignment; the 15 nearest neighbours are usually dominated by one or two groups, and the prevalence factor rarely changes the winner. The one place it did help, rqa (the weak feature set), is where the ensemble itself is least reliable, so the gain there is plausibly luck rather than a systematic correction.
