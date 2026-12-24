# Diffuse features before voting

After np.clip, smooth the rows before voting. Let Dtr be pairwise Euclidean distances between Ztr rows; compute sigma as the median over rows of the 5th-nearest-neighbor distance, using np.argpartition to take the six smallest distances per row and the largest of those. Build Ktr = exp(-Dtr**2/(2*sigma**2)), zero its diagonal, and row-normalize it. Set Ztr_s = 0.5*Ztr + 0.5*Ktr@Ztr; for test rows build Kte from distances to Ztr with the same sigma, row-normalize it, and set Zte_s = 0.5*Zte + 0.5*Kte@Ztr_s; then run the existing vote_links on Ztr_s and Zte_s.

Why: Crawling was recorded twice, so its weak rqa segments should form two nearby patches. Diffusion averages each segment with its closest neighbors, letting the crawling patches coalesce while large task gaps survive.

## run_python test diffusion + vote_links on rqa, seed 1

```python
import numpy as np
from movement_lab import load, folds, score, vote_links

def diffuse(Ztr, Zte):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    # pairwise distances
    def pdist(A, B):
        a2 = (A*A).sum(1)[:, None]; b2 = (B*B).sum(1)[None, :]
        d2 = a2 + b2 - 2.0 * A @ B.T
        np.maximum(d2, 0, out=d2)
        return np.sqrt(d2)
    Dtr = pdist(Ztr, Ztr)
    n = Ztr.shape[0]
    idx = np.argpartition(Dtr, 5, axis=1)[:, :6]  # self + 5 nearest
    fifth = Dtr[np.arange(n)[:, None], idx].max(1)
    sigma = np.median(fifth)
    Ktr = np.exp(-Dtr**2 / (2*sigma**2))
    np.fill_diagonal(Ktr, 0.0)
    Ktr /= Ktr.sum(1, keepdims=True)
    Ztr_s = 0.5*Ztr + 0.5*(Ktr @ Ztr)
    Dte = pdist(Zte, Ztr)
    Kte = np.exp(-Dte**2 / (2*sigma**2))
    Kte /= Kte.sum(1, keepdims=True)
    Zte_s = 0.5*Zte + 0.5*(Kte @ Ztr_s)
    return Ztr_s, Zte_s

def cluster(Ztr, Zte, seed):
    Ztr_s, Zte_s = diffuse(Ztr, Zte)
    return vote_links(Ztr_s, Zte_s, seed, maps=20, size=7, passes=200)

# quick check
X, y, child = load("rqa")
f = folds(child, 1, k=9)
tr = np.concatenate([f[i] for i in range(8)]); te = f[8]
gtr, gte = cluster(X[tr], X[te], 0)
print("groups tr:", len(set(gtr.tolist())), "te:", len(set(gte.tolist())))
import time
t0 = time.time(); r = score(cluster, sets=("rqa",), seeds=(1,)); print(r, f"{time.time()-t0:.1f}s")

```

```
script: scripts/step01.py
exit code: 0   time: 1.94 s
--- stdout ---
groups tr: 7 te: 7
{'rqa': 0.7777777777777778, 'mean': 0.7777777777777778} 1.5s

```

## run_python baseline scores of current best on rqa+autocorr seed 1

```python
import numpy as np
from movement_lab import load, score, vote_links

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

r1 = score(best_cluster, sets=("rqa","autocorr"), seeds=(1,))
print("best:", r1)

```

```
script: scripts/step02.py
exit code: 0   time: 2.35 s
--- stdout ---
best: {'rqa': 0.8055555555555556, 'autocorr': 0.9652777777777778, 'mean': 0.8854166666666667}

```

## run_python diffusion on rqa+autocorr, seeds 1 and 2

```python
import numpy as np
from movement_lab import score, vote_links

def diffuse(Ztr, Zte):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    def pdist(A, B):
        a2 = (A*A).sum(1)[:, None]; b2 = (B*B).sum(1)[None, :]
        d2 = a2 + b2 - 2.0 * A @ B.T
        np.maximum(d2, 0, out=d2)
        return np.sqrt(d2)
    Dtr = pdist(Ztr, Ztr)
    n = Ztr.shape[0]
    idx = np.argpartition(Dtr, 5, axis=1)[:, :6]
    sigma = np.median(Dtr[np.arange(n)[:, None], idx].max(1))
    Ktr = np.exp(-Dtr**2 / (2*sigma**2)); np.fill_diagonal(Ktr, 0.0); Ktr /= Ktr.sum(1, keepdims=True)
    Ztr_s = 0.5*Ztr + 0.5*(Ktr @ Ztr)
    Kte = np.exp(-pdist(Zte, Ztr)**2 / (2*sigma**2)); Kte /= Kte.sum(1, keepdims=True)
    Zte_s = 0.5*Zte + 0.5*(Kte @ Ztr_s)
    return Ztr_s, Zte_s

def diff_cluster(Ztr, Zte, seed):
    a, b = diffuse(Ztr, Zte)
    return vote_links(a, b, seed, maps=20, size=7, passes=200)

print("diffusion rqa+autocorr seeds(1,2):", score(diff_cluster, sets=("rqa","autocorr"), seeds=(1,2)))

```

```
script: scripts/step03.py
exit code: 0   time: 5.59 s
--- stdout ---
diffusion rqa+autocorr seeds(1,2): {'rqa': 0.7650462962962963, 'autocorr': 0.9502314814814815, 'mean': 0.8576388888888888}

```

## run_python baseline on seeds 1 and 2 for fair comparison

```python
import numpy as np
from movement_lab import score, vote_links

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

print("best rqa+autocorr seeds(1,2):", score(best_cluster, sets=("rqa","autocorr"), seeds=(1,2)))

```

```
script: scripts/step04.py
exit code: 0   time: 4.56 s
--- stdout ---
best rqa+autocorr seeds(1,2): {'rqa': 0.8032407407407407, 'autocorr': 0.9652777777777778, 'mean': 0.8842592592592593}

```

## score diffuse (5-NN kernel, alpha 0.5) before vote_links

```python
import numpy as np
from movement_lab import vote_links


def diffuse(Ztr, Zte):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    def pdist(A, B):
        a2 = (A*A).sum(1)[:, None]; b2 = (B*B).sum(1)[None, :]
        d2 = a2 + b2 - 2.0 * A @ B.T
        np.maximum(d2, 0, out=d2)
        return np.sqrt(d2)
    Dtr = pdist(Ztr, Ztr)
    n = Ztr.shape[0]
    idx = np.argpartition(Dtr, 5, axis=1)[:, :6]
    sigma = np.median(Dtr[np.arange(n)[:, None], idx].max(1))
    Ktr = np.exp(-Dtr**2 / (2*sigma**2))
    np.fill_diagonal(Ktr, 0.0)
    Ktr /= Ktr.sum(1, keepdims=True)
    Ztr_s = 0.5*Ztr + 0.5*(Ktr @ Ztr)
    Kte = np.exp(-pdist(Zte, Ztr)**2 / (2*sigma**2))
    Kte /= Kte.sum(1, keepdims=True)
    Zte_s = 0.5*Zte + 0.5*(Kte @ Ztr_s)
    return Ztr_s, Zte_s


def cluster(Ztr, Zte, seed):
    Ztr_s, Zte_s = diffuse(Ztr, Zte)
    return vote_links(Ztr_s, Zte_s, seed, maps=20, size=7, passes=200)

```

```
mean 0.8605, best so far 0.8872 on the same seeds: -0.0266 (standard error 0.0051; children better / worse: 2 / 35)
  rqa       0.7703  (-0.0405)
  autocorr  0.9508  (-0.0127)
time 2.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the diffusion idea: after np.clip, computed a 5-NN Gaussian kernel (sigma = median of 5th-nearest-neighbor distances), row-normalized it, and blended each row 50% with its kernel-averaged neighborhood (test rows blended with the smoothed training rows), then ran the existing vote_links(20 maps, size 7, passes 200). Score on the fixed scorer: mean 0.8605 vs best 0.8872 (-0.027), rqa -0.041, autocorr -0.013, with 2/35 children better. Clearly worse, so I did not rescue it with other ideas. Most likely reason: the rqa features are weak and noisy, and averaging each segment with its ~5 nearest neighbors blurs the task signal rather than coalescing the crawling patches — it mixes in segments from other tasks, so the prototypes and links become less discriminative. Guess: crawling's two recordings may not actually be spatially adjacent patches in the smoothed space, so the premise of the idea (patch coalescence) does not pay off.
