# Gaussian smoothing before distance computation

After clipping Ztr and Zte to [-3,3], convolve each feature column with a narrow Gaussian kernel (sigma=0.5) before computing Manhattan distances. Implement as: for each column, compute W[i,j] = exp(-(i-j)²/(2*0.5²)) for |i-j|≤3, then multiply and sum to smooth. This softens the discrete step boundaries that Manhattan distance amplifies in heavy-tailed data.

Why: The heavy tails create sharp density transitions that Manhattan distance treats as large jumps. Smoothing at sigma=0.5 blurs these boundaries enough to reduce noise sensitivity while preserving cluster structure.

## run_python Test Gaussian column smoothing (sigma 0.5 and 1.0) vs best on one set/seed

```python
import numpy as np, time
import movement_lab as ml

def smooth(Z, ref, sigma):
    """Kernel-smooth each column: value -> weighted avg of ref values near it."""
    out = np.empty_like(Z, dtype=float)
    for c in range(Z.shape[1]):
        d = Z[:, c][:, None] - ref[:, c][None, :]
        W = np.exp(-(d * d) / (2 * sigma * sigma))
        out[:, c] = W @ ref[:, c] / W.sum(axis=1)
    return out

def make(sigma):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        Ztr = smooth(Ztr, Ztr, sigma)
        Zte = smooth(Zte, Ztr, sigma)
        return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return cluster

for sigma in (0.5, 1.0):
    t = time.time()
    r = ml.score(make(sigma), sets=("autocorr",), seeds=(1,))
    print(sigma, r, "%.1fs" % (time.time() - t))

t = time.time()
r = ml.score(lambda a, b, s: ml.vote_links(np.clip(a,-3,3), np.clip(b,-3,3), s, maps=30, size=8, passes=100), sets=("autocorr",), seeds=(1,))
print("best", r, "%.1fs" % (time.time() - t))
```

```
script: scripts/step01.py
exit code: 0   time: 27.45 s
--- stdout ---
0.5 {'autocorr': 0.8657407407407407, 'mean': 0.8657407407407407} 8.8s
1.0 {'autocorr': 0.4930555555555556, 'mean': 0.4930555555555556} 8.9s
best {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481} 9.6s

```

## run_python Check trend with lighter smoothing sigma=0.25 on two seeds

```python
import numpy as np, time
import movement_lab as ml

def smooth(Z, ref, sigma):
    out = np.empty_like(Z, dtype=float)
    for c in range(Z.shape[1]):
        d = Z[:, c][:, None] - ref[:, c][None, :]
        W = np.exp(-(d * d) / (2 * sigma * sigma))
        out[:, c] = W @ ref[:, c] / W.sum(axis=1)
    return out

def make(sigma):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        Ztr = smooth(Ztr, Ztr, sigma)
        Zte = smooth(Zte, Ztr, sigma)
        return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return cluster

for sigma in (0.25,):
    r = ml.score(make(sigma), sets=("autocorr",), seeds=(1, 2))
    print(sigma, r)
```

```
script: scripts/step02.py
exit code: 0   time: 16.5 s
--- stdout ---
0.25 {'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778}

```

## run_python Best method on same seeds (1,2) for fair comparison

```python
import numpy as np
import movement_lab as ml

def best(Ztr, Zte, seed):
    return ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

print(ml.score(best, sets=("autocorr",), seeds=(1, 2)))
```

```
script: scripts/step03.py
exit code: 0   time: 17.49 s
--- stdout ---
{'autocorr': 0.9016203703703703, 'mean': 0.9016203703703703}

```

## score Gaussian column smoothing (sigma 0.25, kernel over feature values, test smoothed against training rows) before vote_links

```python
import numpy as np
from movement_lab import vote_links


def smooth(Z, ref, sigma=0.25):
    out = np.empty_like(Z, dtype=float)
    for c in range(Z.shape[1]):
        d = Z[:, c][:, None] - ref[:, c][None, :]
        W = np.exp(-(d * d) / (2 * sigma * sigma))
        out[:, c] = W @ ref[:, c] / W.sum(axis=1)
    return out


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Ztr = smooth(Ztr, Ztr)
    Zte = smooth(Zte, Ztr)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8921, best so far 0.8944 on the same seeds: -0.0023 (standard error 0.0034; children better / worse: 19 / 27)
  rqa       0.6458  (+0.0081)
  autocorr  0.9028  (-0.0035)
  spectr    0.9792  (-0.0023)
  mix       0.9676  (-0.0104)
  tsfresh   0.9653  (-0.0035)
time 28.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built Gaussian smoothing of each feature column before the vote_links map. Since the scorer shuffles rows, the kernel was applied over feature values rather than row indices (order-independent); training rows smoothed against themselves, test rows smoothed against training rows (so test groups never depend on other test rows).

Results: the proposed sigma=0.5 was clearly worse on the first test (autocorr 0.866 vs 0.898 best) and sigma=1.0 collapsed the features entirely (0.494). Lighter smoothing (sigma=0.25) matched the best on one set (0.9028 vs 0.9016, within noise) and the full scorer gave mean 0.8921 vs best 0.8944 (-0.0023 ± 0.0034, worse on 4 of 5 sets, only rqa slightly better). Verdict: the idea does not help.

Most likely reason: the voting map's Manhattan distances and multi-map voting are already robust to the heavy tails; smoothing each column toward its local mode mainly removes genuine extreme values that carry task information (the tails here are signal, e.g. task-specific peaks), and the extra blur merges nearby task clusters without reducing the noise sensitivity that was actually limiting accuracy. (Reason not directly tested: the loss of informative outliers.)
