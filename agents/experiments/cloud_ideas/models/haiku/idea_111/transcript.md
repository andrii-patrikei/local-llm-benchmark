# Fit group centres only on segments both halves agree on

In vote_links, split the 20 maps into two halves (maps 0-9 and 10-19), build S_A and S_B from each half exactly as S is built, and run top_vectors and kmeans on each to get labels labA and labB for the training rows. Match the groups of the two runs greedily: take the largest overlap count between labA and labB, pair those groups, remove them, and repeat. Mark a training row as agreed if its matched labels are equal. Recompute the group centres as the mean of unit_rows(U) (from the full S) over the agreed rows only, and keep the full-S labels lab for the training rows. Place each test row to the nearest of these centres, as before.

Why: Rows the two independent halves disagree on are the ones on a border, such as crawling against cone shuffle run. Leaving them out of the centres keeps the centres clean, so the test rows near those borders are placed by the sure part of each group.

## run_python rqa seed 1: runs, time

```python
import sys, time
sys.path.insert(0, "/home/claude/desks/haiku/idea_111")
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
exit code: 0   time: 3.99 s
--- stdout ---
{'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}
time 3.89

```

## score centres fitted only on rows where two map halves agree

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans

MAPS, SIZE, PASSES, GROUPS = 20, 7, 200, 7


def _match(la, lb, k):
    """Greedy matching of the groups of lb to those of la by largest overlap."""
    M = np.zeros((k, k))
    np.add.at(M, (la, lb), 1)
    mapping = np.full(k, -1)
    M = M.copy()
    for _ in range(k):
        i, j = np.unravel_index(M.argmax(), M.shape)
        mapping[j] = i                      # group j of run B corresponds to group i of run A
        M[i, :] = -1
        M[:, j] = -1
    return mapping


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    SA, SB = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(MAPS):
        W = train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        part = Q[np.ix_(a, a)] / (MAPS // 2)
        if i < MAPS // 2:
            SA += part
        else:
            SB += part
        T += Q[np.ix_(b, a)] / MAPS
    S = (SA + SB) / 2                       # same as the full vote of vote_links

    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)

    # two independent halves give their own groupings of the training rows
    _, UA, _ = top_vectors(SA, GROUPS)
    labA, _ = kmeans(unit_rows(UA), GROUPS, seed)
    _, UB, _ = top_vectors(SB, GROUPS)
    labB, _ = kmeans(unit_rows(UB), GROUPS, seed)
    mapping = _match(labA, labB, GROUPS)    # run B group -> run A group
    agreed = mapping[labB] == labA

    Ub = unit_rows(U)
    cen = centres.copy()
    for k in range(GROUPS):
        sel = agreed & (lab == k)
        if sel.any():
            cen[k] = Ub[sel].mean(0)

    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - cen[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8869, best so far 0.8872 on the same seeds: -0.0003 (standard error 0.0003; children better / worse: 0 / 1)
  rqa       0.8102  (-0.0006)
  autocorr  0.9635  (+0.0000)
time 31.4 s. Score calls left: 2.
```

## Summary

```
Built cand.py: vote_links where the 20 maps are split into two halves (SA, SB; full S = their average). Each half gives its own kmeans grouping of the training rows; groups matched greedily by overlap; rows where the matched labels agree are 'agreed'. Group centres (in the full embedding, unit_rows(U)) are the mean over agreed rows of each group; test rows go to the nearest centre. Runs in about 4 s on rqa seed 1. Full score: mean 0.8869 vs best 0.8872 (-0.0003, SE 0.0003, 0 children better / 1 worse); rqa 0.8102 (-0.0006), autocorr 0.9635 (+0.0000). No gain; the change is almost nothing. Most likely reason (guess): the two halves of 10 maps agree on nearly all rows, so the agreed set is almost the full set and the centres barely move.
```

