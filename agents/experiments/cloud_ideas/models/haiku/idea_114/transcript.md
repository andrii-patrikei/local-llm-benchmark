# Tie empty map nodes to their nearest used node

In vote_links, after C = links(Z, W) + diag(2 * bincount(a)), find every node j with C[j].sum() == 0 (no row has it as best node and no row links to it). For each such node, find the nearest node k with C[k].sum() > 0 using lattice(size) distances, and add 1.0 to C[j, k] and to C[k, j]. Then continue with d, Q, S and T as before.

Why: A node that wins no training row has zero links, so it is cut off from the spectral step, and its test rows are placed on nothing; giving it one weak link to its nearest neighbour lets it take part in the grouping without changing the strong links of the used nodes.

## run_python rqa, seed 1: runs, time, accuracy

```python
import time
import movement_lab as ml
import tie

t = time.time()
res = ml.score(tie.cluster, sets=("rqa",), seeds=(1,))
print("result:", res)
print("seconds:", round(time.time() - t, 1))

```

```
script: scripts/step01.py
exit code: 0   time: 3.62 s
--- stdout ---
result: {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}
seconds: 3.5

```

## score tie empty map nodes to their nearest used node with weight 1

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, lattice


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    GROUPS = 7
    G = lattice(size)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        # tie every node with no load to its nearest node that carries load
        dead = np.where(C.sum(1) == 0)[0]
        used = np.where(C.sum(1) > 0)[0]
        for j in dead:
            if len(used) == 0:
                break
            k = used[G[j, used].argmin()]
            C[j, k] += 1.0
            C[k, j] += 1.0
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8872, best so far 0.8872 on the same seeds: +0.0000 (standard error 0.0000; children better / worse: 0 / 0)
  rqa       0.8108  (+0.0000)
  autocorr  0.9635  (+0.0000)
time 28.7 s. Score calls left: 2.
```

## Summary

```
Built tie.py: vote_links unchanged except that after C = links + diag, every node with zero total links is tied to its nearest loaded node on the lattice with weight 1 (both directions). Runs in about 3.5 s per set and seed. Score: mean 0.8872, identical to best (rqa 0.8108 +0.0000, autocorr 0.9635 +0.0000; children better/worse 0/0). No change. Most likely reason (guess): with 20 maps of 49 nodes and 432 training rows, every node already has a best or second-best row, so the empty-node branch never fires and the result is the same as before.
```

