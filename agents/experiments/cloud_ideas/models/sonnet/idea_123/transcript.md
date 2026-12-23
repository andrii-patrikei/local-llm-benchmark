# Gain per feature from leave-one-out twin noise

After the 2 sd clip, for each feature j find for every training row its 5 nearest other training rows by Manhattan distance on the other 26 features (j left out), and let m_j be the mean squared difference in feature j between a row and these neighbours, divided by the training variance of feature j. Set g_j = clip(sqrt(median(m) / m_j), 0.5, 2.0), multiply column j of train and test by g_j, then run vote_links (maps=20, size=7, passes=200) as now.

Why: A channel that the other 26 cannot predict is mostly noise for grouping and gets less gain, while reproducible channels count more; leaving j out stops a noisy feature from choosing its own twins.

## run_python gain spread, runtime

```python
import time, numpy as np, movement_lab as ml
from m import cluster, gains
for s in ("rqa","autocorr"):
    X,y,ch=ml.load(s); Z=np.clip(ml.standardize(X,X)[0],-2,2); g=gains(Z)
    print(s, "gain min/median/max", g.min(), np.median(g), g.max())
t=time.time(); print(ml.score(cluster,sets=("rqa",),seeds=(1,)), time.time()-t)

```

```
script: scripts/step01.py
exit code: 0   time: 5.39 s
--- stdout ---
rqa gain min/median/max 0.5 1.0 2.0
autocorr gain min/median/max 0.5 1.0 1.3474586284506924
{'rqa': 0.7731481481481481, 'mean': 0.7731481481481481} 4.8801069259643555

```

## score feature gains from leave-one-out neighbour noise

```python
import numpy as np
from movement_lab import vote_links, dist


def gains(Z):
    n, F = Z.shape
    D = dist(Z, Z)
    m = np.zeros(F)
    for j in range(F):
        Dj = D - np.abs(Z[:, j][:, None] - Z[:, j][None])
        np.fill_diagonal(Dj, np.inf)
        nb = np.argsort(Dj, axis=1, kind="stable")[:, :5]
        m[j] = ((Z[:, j][:, None] - Z[:, j][nb]) ** 2).mean() / max(Z[:, j].var(), 1e-12)
    return np.clip(np.sqrt(np.median(m) / np.maximum(m, 1e-12)), 0.5, 2.0)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    g = gains(Ztr)
    return vote_links(Ztr * g, Zte * g, seed, maps=20, size=7, passes=200)

```

```
mean 0.8594, best so far 0.8872 on the same seeds: -0.0278 (standard error 0.0057; children better / worse: 4 / 38)
  rqa       0.7691  (-0.0417)
  autocorr  0.9497  (-0.0139)
time 39.3 s. Score calls left: 2.
```

## Summary

```
Built: per-feature gain clip(sqrt(median m / m_j), 0.5, 2) from the 5 neighbours found on the other 26 features, applied after the 2 sd clip, then vote_links unchanged. Score: mean -0.0278 (se 0.0057), rqa -0.042, autocorr -0.014; clearly worse. Guess: predictability by other features measures redundancy more than task signal, so correlated (e.g. crawling-splitting) features are amplified and independent informative ones damped.
```

