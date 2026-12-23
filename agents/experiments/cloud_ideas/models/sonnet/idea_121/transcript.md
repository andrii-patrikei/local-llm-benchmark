# Maps read sparse rows more often than repeated ones

After the 2 sd clip, compute for every training row r_i = Manhattan distance to its 10th nearest other training row and p_i = r_i / sum(r). Inside vote_links (maps=20, size=7, passes=200), train map i not on Ztr but on Zr = Ztr[rng.choice(n, size=n, replace=True, p=p)] with rng = np.random.default_rng(1000*seed+i). Winners, links, the vote matrix and the cut still use all original training and test rows.

Why: Crowded repeated material (crawling is 25% of the rows) then gets fewer nodes and the rarer, spread-out tasks get more resolution, which should help separate cone shuffle run from bench jumping.

## run_python runs, time, group sizes

```python
import time, numpy as np, movement_lab as ml
from m import cluster
def c(a,b,s):
    g,h=cluster(a,b,s); print(np.bincount(g,minlength=7), end=';'); return g,h
t=time.time(); print(ml.score(c,sets=("rqa",),seeds=(1,)), time.time()-t)

```

```
script: scripts/step01.py
exit code: 0   time: 3.72 s
--- stdout ---
[50 46 58 45 82 50 53];[49 49 40 56 63 51 76];[48 50 63 72 50 42 59];[48 50 49 64 54 77 42];[49 45 54 46 56 66 68];[54 67 40 53 76 50 44];[44 49 55 40 74 54 68];[53 44 78 44 49 53 63];[44 50 51 45 55 84 55];{'rqa': 0.8032407407407407, 'mean': 0.8032407407407407} 3.6281793117523193

```

## score maps train on rows resampled by sparseness

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    n = len(Ztr)
    D = dist(Ztr, Ztr)
    r = np.sort(D, axis=1)[:, 10]          # column 0 is the row itself
    p = r / r.sum()
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        rng = np.random.default_rng(1000 * seed + i)
        Zr = Ztr[rng.choice(n, size=n, replace=True, p=p)]
        W = train_map(Zr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8828, best so far 0.8872 on the same seeds: -0.0043 (standard error 0.0026; children better / worse: 7 / 16)
  rqa       0.8015  (-0.0093)
  autocorr  0.9641  (+0.0006)
time 29.2 s. Score calls left: 2.
```

## Summary

```
Built: in vote_links (20 maps, 7x7, 200 passes, 2 sd clip) each map trains on a bootstrap of training rows drawn with probability proportional to the distance to the 10th neighbour; winners, links and cut use all rows. Score: mean -0.0043 (se 0.0026), rqa -0.009, autocorr +0.001; no gain, slightly worse in rqa. Guess: crawling is not denser than the other tasks in feature space, so sparse sampling favours outlying rows instead of freeing nodes from crawling.
```

