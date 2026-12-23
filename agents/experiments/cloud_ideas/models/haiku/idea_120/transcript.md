# Place test rows by distance relative to group spread

In vote_links, keep the training labels lab and the centres exactly as now. For each group j, compute its radius r_j as the median Euclidean distance from the rows of V_train with lab == j to centres[j]. For each test row t, the group is the j that minimises the distance from V[t] to centres[j] divided by r_j. Return these groups as the test groups. No other change.

Why: A group with loose members and a tight group are treated the same by the plain nearest-centre rule, so a test row near the edge of a loose group is pulled into a tight neighbour. Dividing by each group's own spread puts both on the same scale, which should matter most at the boundary between cone shuffle run and bench jumping.

## run_python one feature set, one seed: runs, time, 7 groups

```python
import time
import sys
sys.path.insert(0, "/home/claude/desks/haiku/idea_120")
import numpy as np
from movement_lab import score
from cand import cluster

t = time.time()
r = score(cluster, sets=("rqa",), seeds=(1,))
print("rqa seed1:", r)
print("seconds:", round(time.time() - t, 1))

```

```
script: scripts/step01.py
exit code: 0   time: 7.57 s
--- stdout ---
rqa seed1: {'rqa': 0.7939814814814815, 'mean': 0.7939814814814815}
seconds: 7.4

```

## score test rows placed by distance divided by each group's median spread

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes, groups = 20, 7, 200, 7
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, groups)
    Un = unit_rows(U)
    lab, centres = kmeans(Un, groups, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    # spread of each group: median distance of its training rows to its centre
    r = np.array([np.median(np.sqrt(((Un[lab == j] - centres[j]) ** 2).sum(1)))
                  if (lab == j).any() else 1.0 for j in range(groups)])
    r = np.maximum(r, 1e-9)
    D = np.sqrt(((V[:, None] - centres[None]) ** 2).sum(2))
    return lab, (D / r[None]).argmin(1)

```

```
mean 0.8802, best so far 0.8872 on the same seeds: -0.0069 (standard error 0.0029; children better / worse: 5 / 18)
  rqa       0.7975  (-0.0133)
  autocorr  0.9630  (-0.0006)
time 58.6 s. Score calls left: 2.
```

## Summary

```
Built vote_links with the training labels and centres unchanged. Each group j gets radius r_j = median Euclidean distance from its training rows (unit rows of U) to its centre. A test row goes to the group that minimises distance to centre divided by r_j. Ran in about 7 s on rqa seed 1 with 7 groups. Score on search seeds: mean 0.8802 vs 0.8872 best (-0.0069, standard error 0.0029; children better/worse 5/18); rqa 0.7975 (-0.0133), autocorr 0.9630 (-0.0006). Clearly worse on rqa, so not pursued. Most likely reason (guess): the plain nearest-centre rule already matches the training rows well, and dividing by spread favours the loose groups, which pulls test rows of the tight groups (crawling, cone shuffle run) into the wrong neighbour.
```

