# Weight features by how well groups explain them

Clip to 2 sd and run vote_links (maps=20, size=7, passes=200) once to get training groups. For each feature j compute eta2_j = between-group sum of squares / total sum of squares on the training rows. Set w_j = eta2_j / max(eta2), multiply train and test column j by w_j (same weights for both), then run vote_links again on the weighted data and return that result.

Why: In rqa the weak noisy features dilute the Manhattan distance; features that separate the first grouping well are the reliable ones, so the second pass can separate cone shuffle from bench jumping.

## run_python runs and timing

```python
import time, numpy as np, movement_lab as m
exec(open('/home/claude/desks/sonnet/idea_109/a.py').read())
t=time.time(); print(m.score(cluster, sets=("rqa",), seeds=(1,)), time.time()-t)

```

```
script: scripts/step01.py
exit code: 0   time: 7.12 s
--- stdout ---
{'rqa': 0.8078703703703703, 'mean': 0.8078703703703703} 7.004135847091675

```

## score second vote_links pass on features weighted by eta2 of first-pass groups

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    lab, _ = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
    m = Ztr.mean(0)
    tot = ((Ztr - m) ** 2).sum(0)
    bet = sum((lab == g).sum() * (Ztr[lab == g].mean(0) - m) ** 2 for g in np.unique(lab))
    eta = bet / np.maximum(tot, 1e-12)
    w = eta / max(eta.max(), 1e-12)
    return vote_links(Ztr * w, Zte * w, seed, maps=20, size=7, passes=200)

```

```
mean 0.8814, best so far 0.8872 on the same seeds: -0.0058 (standard error 0.0023; children better / worse: 9 / 19)
  rqa       0.8009  (-0.0098)
  autocorr  0.9618  (-0.0017)
time 56.6 s. Score calls left: 2.
```

## Summary

```
Ran vote_links, weighted each clipped feature by eta2 of the training groups (divided by max), ran vote_links again. Score -0.0058 (se 0.0023): rqa -0.010, autocorr -0.002; children 9 better, 19 worse. Guess: the weights reinforce whatever the first grouping already did, including the crawling split, so they cannot help separate the merged tasks.
```

