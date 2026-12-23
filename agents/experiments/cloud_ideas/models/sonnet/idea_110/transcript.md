# Balanced-size spectral k-means on the vote matrix

In vote_links, keep S, T and the unit-row spectral embedding, but after the ordinary k-means run assignment with a size penalty: repeat 50 times: for each training row choose the group minimising squared distance to its centre + lam * (size_of_group / (n/7) - 1), with lam = 0.3, updating sizes from the previous iteration with damping (penalty = 0.5*old + 0.5*new), then recompute centres. Place test rows with the same centres and final penalties.

Why: Tasks are equally common apart from crawling, so a mild pressure to even sizes lets the freed capacity go to the merged cone shuffle and bench jumping group.

## run_python runs, sizes, timing

```python
import time, numpy as np, movement_lab as m
src=open('/home/claude/desks/sonnet/idea_110/a.py').read()
for lam in (0.0,0.3):
    g={}; exec(src.replace('LAM = 7, 0.3','LAM = 7, 0.3'),g); g['LAM']=lam
    sizes=[]
    def c(a,b,s):
        r=g['cluster'](a,b,s); sizes.append(sorted(np.bincount(r[0],minlength=7).tolist())); return r
    t=time.time(); print(lam, m.score(c, sets=("rqa",), seeds=(1,)), sizes[:2], time.time()-t)

```

```
script: scripts/step01.py
exit code: 0   time: 7.11 s
--- stdout ---
0.0 {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556} [[44, 48, 48, 50, 51, 63, 80], [43, 48, 48, 50, 53, 68, 74]] 3.509836196899414
0.3 {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556} [[44, 48, 48, 50, 52, 63, 79], [43, 48, 49, 50, 53, 67, 74]] 3.51029109954834

```

## run_python larger lambda on rqa and autocorr

```python
import time, numpy as np, movement_lab as m
src=open('/home/claude/desks/sonnet/idea_110/a.py').read()
for lam in (1.0,2.0):
    g={}; exec(src.replace('LAM = 7, 0.3','LAM = 7, 0.3'),g); g['LAM']=lam
    sizes=[]
    def c(a,b,s):
        r=g['cluster'](a,b,s); sizes.append(sorted(np.bincount(r[0],minlength=7).tolist())); return r
    t=time.time(); print(lam, m.score(c, sets=("rqa",), seeds=(1,)), m.score(c, sets=("autocorr",), seeds=(1,)), sizes[:2], time.time()-t)

```

```
script: scripts/step02.py
exit code: 0   time: 14.16 s
--- stdout ---
1.0 {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556} {'autocorr': 0.9606481481481481, 'mean': 0.9606481481481481} [[44, 48, 48, 50, 55, 63, 76], [43, 48, 49, 50, 53, 68, 73]] 7.074508905410767
2.0 {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556} {'autocorr': 0.9490740740740741, 'mean': 0.9490740740740741} [[45, 48, 48, 50, 57, 63, 73], [43, 48, 49, 50, 57, 67, 70]] 6.999678134918213

```

## score size-penalised k-means assignment, lam=1 (0.3 had no visible effect)

```python
import numpy as np
from movement_lab import dist, train_map, links, top_vectors, unit_rows, kmeans

K, LAM = 7, 1.0


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps = 20
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, K)
    lab, C = kmeans(unit_rows(U), K, seed)
    X = unit_rows(U)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    target = len(X) / K
    pen = LAM * (np.bincount(lab, minlength=K) / target - 1)
    for _ in range(50):
        lab = (((X[:, None] - C[None]) ** 2).sum(2) + pen).argmin(1)
        C = np.stack([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(K)])
        pen = 0.5 * pen + 0.5 * LAM * (np.bincount(lab, minlength=K) / target - 1)
    return lab, (((V[:, None] - C[None]) ** 2).sum(2) + pen).argmin(1)

```

```
mean 0.8866, best so far 0.8872 on the same seeds: -0.0006 (standard error 0.0016; children better / worse: 5 / 6)
  rqa       0.8113  (+0.0006)
  autocorr  0.9618  (-0.0017)
time 28.4 s. Score calls left: 2.
```

## Summary

```
Size-penalised k-means on the vote embedding (lam 1.0, since 0.3 changed almost nothing). Score -0.0006 (se 0.0016): rqa +0.001, autocorr -0.002, no effect. Guess: the embedding clusters are compact and far apart, so a size penalty moves only a few border rows and does not undo the crawling split.
```

