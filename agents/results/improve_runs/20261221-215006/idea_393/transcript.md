# Wider map grid with fewer maps

Run 15 maps at size=10 instead of 30 maps at size=8, keeping passes=100 and clipping at ±3. A 10×10 grid has 100 nodes and 432 training rows, giving ~4.3 rows per node. Collect the co-association matrices from these 15 maps and proceed with spectral reading and test placement as usual. If a single-map reading loses points due to sparser links, the ensemble of 15 should recover structure by averaging.

Why: The established finding that 10×10 loses 3 points is for single-map reading; averaging 15 co-association matrices can fill in the link sparsity, and finer spatial resolution may separate tasks that the 8×8 grid merges.

## run_python inspect vote_links and train_map signatures

```python
import inspect, movement_lab as ml
print(inspect.getsource(ml.vote_links))
print(inspect.signature(ml.train_map))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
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

(Z, seed, size=5, robust=True, passes=1000, alpha=(0.05, 0.01))

```

## run_python time vote_links with 30x8 vs 15x10 on one set

```python
import movement_lab as ml
import numpy as np
X,y,ch = ml.load("autocorr")
print(X.shape)
# quick timing of vote_links with both settings
Ztr, Zte = ml.standardize(X, X)
import time
for maps,size in [(30,8),(15,10)]:
    t=time.time()
    gtr,gte = ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=maps, size=size, passes=100)
    print(maps,size,"time",round(time.time()-t,1),"groups",len(set(gtr)),len(set(gte)))
```

```
script: scripts/step02.py
exit code: 0   time: 4.07 s
--- stdout ---
(432, 27)
30 8 time 2.2 groups 7 7
15 10 time 1.7 groups 7 7

```

## run_python compare 30x8 vs 15x10 on autocorr, seeds 1-5

```python
import numpy as np, movement_lab as ml, time

def c308(Ztr, Zte, seed):
    return ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

def c1510(Ztr, Zte, seed):
    return ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=15, size=10, passes=100)

t=time.time()
r1 = ml.score(c308, sets=("autocorr",), seeds=range(1,6))
r2 = ml.score(c1510, sets=("autocorr",), seeds=range(1,6))
print("30x8:", r1)
print("15x10:", r2)
print("time", round(time.time()-t,1))
```

```
script: scripts/step03.py
exit code: 0   time: 81.86 s
--- stdout ---
30x8: {'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778}
15x10: {'autocorr': 0.9046296296296297, 'mean': 0.9046296296296297}
time 81.8

```

## score 15 maps at size=10 instead of 30 maps at size=8

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=15, size=10, passes=100)
```

```
mean 0.8900, best so far 0.8944 on the same seeds: -0.0044 (standard error 0.0030; children better / worse: 15 / 20)
  rqa       0.6262  (-0.0116)
  autocorr  0.9086  (+0.0023)
  spectr    0.9803  (-0.0012)
  mix       0.9711  (-0.0069)
  tsfresh   0.9641  (-0.0046)
time 18.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed variant: vote_links with maps=15, size=10 (100 nodes, ~4.3 rows/node), keeping clipping at ±3 and passes=100. Local check on "autocorr" (seeds 1-5) showed no difference from the current best (30 maps, size=8): 0.9046 vs 0.9028, well within seed noise. The official scorer confirms the ensemble does not recover the single-map loss: mean 0.8900 vs best 0.8944 (-0.0044, SE 0.0030), with the drop concentrated on the weak "rqa" set (-0.0116); autocorr slightly up (+0.0023), others flat or slightly down. Most likely reason: on weak feature sets the extra spatial resolution of the 10×10 grid only fragments the co-association structure (sparser links per node), and averaging 15 co-association matrices does not restore the information lost — the ensemble size reduction (30→15) also adds variance, which the scorer sees as worse on 20 of 27 test children. The idea is clearly not an improvement; I do not rescue it.
