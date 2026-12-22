# Weighted nearest-neighbour test placement

After the ensemble returns gtr (training groups), compute Manhattan distances from each test row to all 432 training rows. For each test row, take the 15 nearest training rows. Assign the test row's group as the majority group among those 15, but weight each neighbour's vote by 1/(distance + epsilon) where epsilon = 1.0 to prevent division by near-zero distances. Use these weighted votes to determine the group.

Why: Distance-weighted kNN gives closer neighbours more influence, reducing the chance that a distant training row from a neighbouring task region pulls the test row away from its correct group. The weighting softens the hard cutoff of unweighted kNN without losing locality.

## run_python inspect vote_links and folder contents

```python
import movement_lab, inspect
print(inspect.getsource(movement_lab.vote_links))
import os
print(os.listdir('.'))
```

```
script: scripts/step01.py
exit code: 0   time: 0.09 s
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

['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']

```

## run_python check available functions for splitting

```python
import numpy as np, movement_lab, time
from movement_lab import vote_links, load, dist

def cluster(Ztr, Zte, seed, k=15, eps=1.0):
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, manhattan=True)
    idx = np.argsort(D, axis=1)[:, :k]
    w = 1.0 / (D[np.arange(len(D))[:, None], idx] + eps)
    gte = np.empty(len(Zte), int)
    for i in range(len(Zte)):
        votes = np.bincount(gtr[idx[i]], weights=w[i], minlength=8)
        gte[i] = votes.argmax()
    return gtr, gte

for name in ("autocorr", "mix"):
    X, y, ch = load(name)
    Ztr, Zte, ytr, yte = movement_lab.split(name, 1) if hasattr(movement_lab,'split') else (None,)*4
    break
print([f for f in dir(movement_lab) if not f.startswith('_')])
```

```
script: scripts/step02.py
exit code: 0   time: 0.15 s
--- stdout ---
['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']

```

## run_python test weighted kNN idea on autocorr, seed 1

```python
import numpy as np, time, movement_lab
from movement_lab import vote_links, load, dist, standardize, folds

def cluster(Ztr, Zte, seed, k=15, eps=1.0):
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, manhattan=True)
    idx = np.argsort(D, axis=1)[:, :k]
    w = 1.0 / (D[np.arange(len(D))[:, None], idx] + eps)
    gte = np.empty(len(Zte), int)
    for i in range(len(Zte)):
        votes = np.bincount(gtr[idx[i]], weights=w[i], minlength=8)
        gte[i] = votes.argmax()
    return gtr, gte

t=time.time()
print(movement_lab.score(cluster, sets=("autocorr",), seeds=(1,)))
print("time", time.time()-t)
```

```
script: scripts/step03.py
exit code: 0   time: 11.85 s
--- stdout ---
{'autocorr': 0.9050925925925926, 'mean': 0.9050925925925926}
time 11.757451295852661

```

## run_python compare plain vs weighted kNN variants locally

```python
import numpy as np, movement_lab
from movement_lab import vote_links, dist

def make(k, eps):
    def cluster(Ztr, Zte, seed):
        gtr, gte0 = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        D = dist(Zte, Ztr, manhattan=True)
        idx = np.argsort(D, axis=1)[:, :k]
        w = 1.0 / (D[np.arange(len(D))[:, None], idx] + eps)
        gte = np.empty(len(Zte), int)
        for i in range(len(Zte)):
            votes = np.bincount(gtr[idx[i]], weights=w[i], minlength=8)
            gte[i] = votes.argmax()
        return gtr, gte
    return cluster

for name in ("autocorr","spectr"):
    print(name, "plain", movement_lab.score(lambda a,b,s: vote_links(np.clip(a,-3,3),np.clip(b,-3,3),s,maps=30,size=8,passes=100), sets=(name,), seeds=(1,2)))
    for k in (5,15,25):
        print(name, f"k={k},eps=1", movement_lab.score(make(k,1.0), sets=(name,), seeds=(1,2)))
    print(name, f"k=15,eps=0.3", movement_lab.score(make(15,0.3), sets=(name,), seeds=(1,2)))
```

```
script: scripts/step04.py
exit code: None   time: 120.03 s
--- stdout ---
autocorr plain {'autocorr': 0.9016203703703703, 'mean': 0.9016203703703703}
autocorr k=5,eps=1 {'autocorr': 0.9039351851851852, 'mean': 0.9039351851851852}
autocorr k=15,eps=1 {'autocorr': 0.90625, 'mean': 0.90625}
autocorr k=25,eps=1 {'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778}
autocorr k=15,eps=0.3 {'autocorr': 0.9050925925925926, 'mean': 0.9050925925925926}
spectr plain {'spectr': 0.9814814814814815, 'mean': 0.9814814814814815}

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python compare on spectr and rqa

```python
import numpy as np, movement_lab
from movement_lab import vote_links, dist

def make(k=15, eps=1.0):
    def cluster(Ztr, Zte, seed):
        gtr, _ = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)
        D = dist(Zte, Ztr, manhattan=True)
        idx = np.argsort(D, axis=1)[:, :k]
        w = 1.0/(D[np.arange(len(D))[:,None], idx]+eps)
        gte = np.array([np.bincount(gtr[idx[i]], weights=w[i], minlength=8).argmax() for i in range(len(Zte))])
        return gtr, gte
    return cluster

plain = lambda a,b,s: vote_links(np.clip(a,-3,3),np.clip(b,-3,3),s,maps=30,size=8,passes=100)
for name in ("spectr","rqa"):
    print(name,"plain",movement_lab.score(plain,sets=(name,),seeds=(1,2))["mean"])
    print(name,"knn15",movement_lab.score(make(),sets=(name,),seeds=(1,2))["mean"])
```

```
script: scripts/step05.py
exit code: 0   time: 64.58 s
--- stdout ---
spectr plain 0.9814814814814815
spectr knn15 0.9849537037037037
rqa plain 0.6400462962962963
rqa knn15 0.6400462962962963

```

## run_python compare on mix and tsfresh

```python
import numpy as np, movement_lab
from movement_lab import vote_links, dist

def make(k=15, eps=1.0):
    def cluster(Ztr, Zte, seed):
        gtr, _ = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)
        D = dist(Zte, Ztr, manhattan=True)
        idx = np.argsort(D, axis=1)[:, :k]
        w = 1.0/(D[np.arange(len(D))[:,None], idx]+eps)
        gte = np.array([np.bincount(gtr[idx[i]], weights=w[i], minlength=8).argmax() for i in range(len(Zte))])
        return gtr, gte
    return cluster
plain = lambda a,b,s: vote_links(np.clip(a,-3,3),np.clip(b,-3,3),s,maps=30,size=8,passes=100)
for name in ("mix","tsfresh"):
    print(name,"plain",movement_lab.score(plain,sets=(name,),seeds=(1,2))["mean"])
    print(name,"knn15",movement_lab.score(make(),sets=(name,),seeds=(1,2))["mean"])
```

```
script: scripts/step06.py
exit code: 0   time: 67.04 s
--- stdout ---
mix plain 0.9780092592592593
mix knn15 0.9756944444444444
tsfresh plain 0.9699074074074074
tsfresh knn15 0.96875

```

## score weighted kNN (k=15, eps=1) replaces the ensemble's own test placement

```python
import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    # distance-weighted nearest-neighbour placement of the test rows
    k, eps = 15, 1.0
    D = dist(Zte, Ztr, manhattan=True)
    idx = np.argsort(D, axis=1)[:, :k]
    w = 1.0 / (D[np.arange(len(D))[:, None], idx] + eps)
    gte = np.empty(len(Zte), int)
    for i in range(len(Zte)):
        gte[i] = np.bincount(gtr[idx[i]], weights=w[i], minlength=8).argmax()
    return gtr, gte
```

```
mean 0.8956, best so far 0.8944 on the same seeds: +0.0012 (standard error 0.0018; children better / worse: 12 / 12)
  rqa       0.6412  (+0.0035)
  autocorr  0.9086  (+0.0023)
  spectr    0.9838  (+0.0023)
  mix       0.9769  (-0.0012)
  tsfresh   0.9676  (-0.0012)
time 24.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the vote_links ensemble (30 robust 8x8 maps, clipped features) for the training groups, then the test rows are placed by weighted nearest neighbours instead of by the ensemble's own V-space k-means assignment: Manhattan distance from each test row to all training rows, the 15 nearest neighbours, each vote weighted 1/(distance+1.0), group = weighted majority. Runs fine (~12 s per fold), gives at most 7 groups, deterministic, per-row (no dependence on other test rows).

Score (all five sets, same seeds as best): mean 0.8956 vs best 0.8944, i.e. +0.0012 with standard error 0.0018; 12 children better, 12 children worse. Per set: rqa +0.0035, autocorr +0.0023, spectr +0.0023, mix -0.0012, tsfresh -0.0012. Local checks on two seeds agreed (autocorr +0.005, spectr +0.003, rqa 0.000, mix -0.002, tsfresh -0.001); k=5 and k=25 were no better than k=15.

Verdict: not a real improvement — the effect is inside seed-to-seed noise and split evenly between children. Most likely reason (guess, untested): the ensemble already places test rows in a space where the neighbourhood structure is smooth, so its assignment is close to the k-nearest-training-rows majority; distance weighting only re-weights neighbours that mostly agree anyway, and in the heavy-tailed mix/tsfresh sets the Manhattan distances are dominated by extreme coordinates, so the 15 nearest rows are about as noisy as the ensemble's global assignment. Weighted kNN also inherits every error of gtr, whereas the ensemble's V-space assignment can partially correct them (guess).
