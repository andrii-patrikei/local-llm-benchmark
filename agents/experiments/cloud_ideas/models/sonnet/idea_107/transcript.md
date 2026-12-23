# One diffusion step toward nearest training segments

After clipping to 2 sd, replace every training row by 0.5*itself + 0.5*the mean of its 10 nearest other training rows (Manhattan distance, computed on the clipped rows). Replace every test row by 0.5*itself + 0.5*the mean of its 10 nearest original (unsmoothed) training rows, averaging the original training rows. Then run the current vote_links unchanged.

Why: Segments of one task lie together, so local averaging shrinks the noise inside a task and makes the weak rqa borders between cone shuffle and bench jumping clearer.

## score one diffusion step, 10 neighbours, half weight

```python
import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    D = dist(Ztr, Ztr)
    np.fill_diagonal(D, np.inf)
    nb = np.argsort(D, axis=1, kind="stable")[:, :10]
    A = 0.5 * Ztr + 0.5 * Ztr[nb].mean(1)
    nt = np.argsort(dist(Zte, Ztr), axis=1, kind="stable")[:, :10]
    B = 0.5 * Zte + 0.5 * Ztr[nt].mean(1)
    return vote_links(A, B, seed, maps=20, size=7, passes=200)

```

```
mean 0.8851, best so far 0.8872 on the same seeds: -0.0020 (standard error 0.0035; children better / worse: 11 / 17)
  rqa       0.7998  (-0.0110)
  autocorr  0.9705  (+0.0069)
time 16.3 s. Score calls left: 2.
```

## Summary

```
Built: one half-weight diffusion step to 10 nearest training rows for train and test, then vote_links. Score: mean -0.0020 (rqa -0.011, autocorr +0.007), no clear change. Guess: smoothing sharpens clean autocorr clusters but in rqa neighbours often belong to another task, so borders blur.
```

