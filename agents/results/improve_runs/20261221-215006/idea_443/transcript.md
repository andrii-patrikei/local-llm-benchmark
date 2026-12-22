# Project onto dominant motion directions

After the existing ±3 clipping, center the training columns and compute their SVD. Project both training and test arrays onto the leading 12 right-singular vectors without rescaling, then run the unchanged 30-map vote_links ensemble.

Why: The standardized features include low-variance, noise-dominated coordinates that can still affect Manhattan winners. Keeping only the shared dominant directions should make the links reflect broader movement patterns rather than isolated feature tails.

## run_python Run the SVD-projection variant once on one feature set, check timing and group count

```python
import time
import numpy as np
from movement_lab import vote_links, load, standardize

def proj(Ztr, Zte, k=12):
    mu = Ztr.mean(0)
    U, S, Vt = np.linalg.svd(Ztr - mu, full_matrices=False)
    V = Vt[:k].T
    return (Ztr - mu) @ V, (Zte - mu) @ V

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Ztr, Zte = proj(Ztr, Zte, 12)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
Ztr, Zte = standardize(X, X)
rng = np.random.default_rng(1)
idx = rng.permutation(len(X))
t = idx[:len(X)//3]
Ztr, Zte = Ztr[np.setdiff1d(idx, t)], Ztr[t]
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0, "n groups", len(set(gtr)), len(set(gte)))
```

```
script: scripts/step01.py
exit code: 0   time: 0.7 s
--- stdout ---
time 0.617203950881958 n groups 7 7

```

## score SVD projection onto 12 dominant directions before the 30-map vote_links

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    mu = Ztr.mean(0)
    U, S, Vt = np.linalg.svd(Ztr - mu, full_matrices=False)
    V = Vt[:12].T
    Ztr, Zte = (Ztr - mu) @ V, (Zte - mu) @ V
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8898, best so far 0.8944 on the same seeds: -0.0046 (standard error 0.0044; children better / worse: 18 / 26)
  rqa       0.6968  (+0.0590)
  autocorr  0.8727  (-0.0336)
  spectr    0.9803  (-0.0012)
  mix       0.9248  (-0.0532)
  tsfresh   0.9745  (+0.0058)
time 11.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the SVD-projection variant: after the ±3 clipping, centered the training columns, computed the SVD, projected training and test rows onto the 12 leading right-singular vectors (no rescaling), then ran the unchanged 30-map vote_links ensemble. It runs fast (0.6 s on one set) and yields 7 groups. Score: mean 0.8898 vs best 0.8944, i.e. -0.0046 (children better/worse 18/26) — within the seed noise and not an improvement. It helped on the weak feature set (rqa +0.059) and was flat on spectr/tsfresh, but lost on the stronger sets (autocorr -0.034, mix -0.053). Most likely reason (guess): dropping to 12 directions discards real discriminative signal in the remaining coordinates for the richer feature sets, while the low-variance coordinates only mattered in the weak rqa set. I did not tune k or try a different projection since that would be rescuing the idea.
