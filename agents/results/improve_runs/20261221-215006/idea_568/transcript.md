# Mahalanobis distance using group covariance

After vote_links produces gtr, compute the pooled within-group covariance matrix Σ_w from the quantile-normalized training features (average of per-group covariance matrices). For test placement, compute Mahalanobis distances from each test row to each group centroid using Σ_w^{-1}, and assign each test row to the nearest centroid. This replaces the spectral Nyström projection for test assignment.

Why: The spectral embedding compresses 27-d information into 7 dimensions and may lose discriminative directions; Mahalanobis on the full 27-d space with the estimated correlation structure of the groups captures inter-feature covariance that Euclidean distance ignores.

## run_python Does the Mahalanobis test-placement version run, how fast, and what accuracy on autocorr seed 1

```python
import time
import math
import numpy as np
from movement_lab import vote_links, score


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    d = Ztr.shape[1]
    Sw = np.zeros((d, d))
    ntot = 0
    for g in np.unique(gtr):
        Xg = Ztr[gtr == g]
        n = len(Xg)
        if n > 1:
            Sw += np.cov(Xg, rowvar=False) * (n - 1)
            ntot += n - 1
    if ntot > 0:
        Sw /= ntot
    Sinv = np.linalg.pinv(Sw)
    gs = np.unique(gtr)
    cent = np.stack([Ztr[gtr == g].mean(0) for g in gs])
    diff = Zte[:, None, :] - cent[None, :, :]
    dist = np.einsum('nki,ij,nkj->nk', diff, Sinv, diff)
    gte = dist.argmin(1)
    return gtr, gte


t0 = time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,))
print("time %.1fs" % (time.time() - t0))
print(res)
```

```
script: scripts/step01.py
exit code: 0   time: 11.37 s
--- stdout ---
time 11.3s
{'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}

```

## score vote_links training groups, test rows placed by Mahalanobis nearest centroid with pooled within-group covariance instead of spectral Nystrom placement

```python
import math
import numpy as np
from movement_lab import vote_links


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    d = Ztr.shape[1]
    Sw = np.zeros((d, d))
    ntot = 0
    for g in np.unique(gtr):
        Xg = Ztr[gtr == g]
        n = len(Xg)
        if n > 1:
            Sw += np.cov(Xg, rowvar=False) * (n - 1)
            ntot += n - 1
    if ntot > 0:
        Sw /= ntot
    Sinv = np.linalg.pinv(Sw)
    gs = np.unique(gtr)
    cent = np.stack([Ztr[gtr == g].mean(0) for g in gs])
    diff = Zte[:, None, :] - cent[None, :, :]
    dist = np.einsum('nki,ij,nkj->nk', diff, Sinv, diff)
    gte = dist.argmin(1)
    return gtr, gte
```

```
mean 0.8975, best so far 0.9009 on the same seeds: -0.0035 (standard error 0.0040; children better / worse: 15 / 23)
  rqa       0.6644  (+0.0104)
  autocorr  0.9016  (+0.0023)
  spectr    0.9780  (-0.0116)
  mix       0.9792  (-0.0093)
  tsfresh   0.9641  (-0.0093)
time 40.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: kept the current best pipeline (quantile normalization + 30-vote vote_links with size-8 maps) for the training groups, then replaced the spectral Nyström test placement with Mahalanobis nearest-centroid: pooled within-group covariance Σ_w from the quantile-normalized training rows (sum of (n_g−1)·cov_g over groups, divided by Σ(n_g−1), inverted with pinv), test rows assigned to the centroid minimizing (x−c_g)ᵀ Σ_w⁻¹ (x−c_g). Each test row is placed independently, groups come only from Ztr, deterministic.

Scores: mean 0.8975 across the five sets vs best 0.9009 → −0.0035, SE 0.0040 (inconclusive, no improvement). Per set: rqa +0.0104, autocorr +0.0023, spectr −0.0116, mix −0.0093, tsfresh −0.0093. So the full-covariance reweighting helps only on the weak, low-information sets and hurts on the strong ones.

Most likely reason: with only ~60 training rows per group, a 27×27 within-group covariance is poorly estimated; its inverse injects estimation noise into the test placement, whereas the spectral link projection was already extracting the discriminative structure. That the gain appears only on rqa (where the covariance is dominated by noise anyway) suggests the Mahalanobis metric mostly reweights noise directions, not signal — untested (guess). Conclusion: no improvement over vote_links with its native test placement; discarded.
