# Place test rows by mean link affinity per group

Keep vote_links exactly as it is up to the lab line that gives the groups lab of the training rows. Do not compute V or the centres. For each test row t, and each group k, take the training rows j with lab[j] == k and compute score[t, k] as the mean of T[t, j] over those rows (T is the test-by-training affinity matrix already built in the loop, normalised by its row sum). The group of test row t is the argmax of score[t, :]. If a group has no training rows, its score is 0. Return lab and these test groups.

Why: The affinity T already says how strongly each test segment shares nodes with each training segment, across all 20 maps. Averaging it per group uses the whole pattern of links at the end, instead of a single centre that was fixed before the test segment was seen.

## run_python rqa seed 1: runs, time

```python
import sys, time
sys.path.insert(0, "/home/claude/desks/haiku/idea_112")
import numpy as np
import movement_lab as ml
from cand import cluster

t = time.time()
r = ml.score(cluster, sets=("rqa",), seeds=(1,))
print(r)
print("time", round(time.time() - t, 2))

```

```
script: scripts/step01.py
exit code: 0   time: 3.57 s
--- stdout ---
{'rqa': 0.8078703703703703, 'mean': 0.8078703703703703}
time 3.48

```

## score test rows placed by mean link affinity per group

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans

MAPS, SIZE, PASSES, GROUPS = 20, 7, 200, 7


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(MAPS):
        W = train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / MAPS
        T += Q[np.ix_(b, a)] / MAPS
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)

    # placing: mean affinity of each test row to the training rows of each group
    T = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    score = np.zeros((len(Zte), GROUPS))
    for k in range(GROUPS):
        members = lab == k
        if members.any():
            score[:, k] = T[:, members].mean(1)
    return lab, score.argmax(1)

```

```
mean 0.8880, best so far 0.8872 on the same seeds: +0.0009 (standard error 0.0011; children better / worse: 5 / 4)
  rqa       0.8142  (+0.0035)
  autocorr  0.9618  (-0.0017)
time 28.3 s. Score calls left: 2.
```

## Summary

```
Built cand.py: vote_links with the placing step replaced. Test rows are scored per group by the mean of their row-normalised affinity T to the training rows of that group, and take the argmax. Ran on rqa seed 1 (0.808, 3.5 s). Full score: mean 0.8880 vs best 0.8872 (+0.0009, SE 0.0011, 5 children better / 4 worse); rqa 0.8142 (+0.0035), autocorr 0.9618 (-0.0017). Within noise, not a clear gain, so I did not tune further. Most likely reason (guess): averaging over whole groups loses the close neighbours that the centre rule and the kNN rule both use, so the gain on rqa is small and the change is mostly noise.
```

