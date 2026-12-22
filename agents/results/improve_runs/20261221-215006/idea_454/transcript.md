# Weight features by between-task discriminability

After clipping, for each of the 27 feature columns compute the ratio of between-group variance to within-group variance using the ensemble's final training groups (gtr from vote_links). This gives a 27-element weight vector w. Then re-weight both Ztr and Zte by multiplying each column by w[j]/sum(w) before running a second pass of vote_links (30 maps, size=8, passes=100) on the re-weighted features. Use the second pass's output as the final result.

Why: The ensemble's initial grouping provides a rough task signal that can identify which features actually separate tasks. Re-weighting to emphasize discriminative features should improve the second ensemble's map quality, particularly on the weak rqa set where most features are noisy.

## run_python check vote_links signature

```python
import inspect, movement_lab
print(inspect.signature(movement_lab.vote_links))
print(inspect.signature(movement_lab.score))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
(Ztr, Zte, seed, maps=10, size=5, passes=200)
(cluster, sets=('rqa', 'autocorr', 'spectr', 'mix', 'tsfresh'), seeds=range(0, 3), k=9, jobs=None)

```

## run_python test two-pass weighted vote_links on rqa

```python
import numpy as np, time, movement_lab
from movement_lab import vote_links, load, standardize

def cluster(Ztr, Zte, seed):
    Ztr = np.clip(Ztr, -3, 3)
    Zte = np.clip(Zte, -3, 3)
    # first pass
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    # weights: between-group / within-group variance per column
    w = np.zeros(Ztr.shape[1])
    for j in range(Ztr.shape[1]):
        x = Ztr[:, j]
        overall = x.mean()
        between = 0.0
        within = 0.0
        for g in np.unique(gtr):
            xg = x[gtr == g]
            if len(xg) == 0: continue
            between += len(xg) * (xg.mean() - overall) ** 2
            within += ((xg - xg.mean()) ** 2).sum()
        w[j] = between / (within / len(x) + 1e-6)
    w = w / w.sum()
    Zwtr = Ztr * w
    Zwte = Zte * w
    gtr2, gte2 = vote_links(Zwtr, Zwte, seed, maps=30, size=8, passes=100)
    return gtr2, gte2

# quick timing on rqa
X, y, child = load("rqa")
folds = movement_lab.folds(child, 1)
tr = folds[0]; te = folds[1]
Ztr = X[tr]; Zte = X[te]
Ztr, Zte = standardize(X, X)  # roughly what scorer does? check
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", len(np.unique(gtr)), len(np.unique(gte)))
acc = (np.mean([np.sum(y[te][gte==g]==np.bincount(y[te][gte==g]).argmax()) for g in np.unique(gte)])/len(te))
print("rough acc", acc)
```

```
script: scripts/step02.py
exit code: 0   time: 0.57 s
--- stdout ---
time 0.48131537437438965 groups 7 7
rough acc 0.07142857142857142

```

## run_python local score of candidate vs best on rqa seed 1

```python
import numpy as np, time, movement_lab
from movement_lab import vote_links

def cand(Ztr, Zte, seed):
    Ztr = np.clip(Ztr, -3, 3); Zte = np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    w = np.zeros(Ztr.shape[1])
    for j in range(Ztr.shape[1]):
        x = Ztr[:, j]; overall = x.mean(); between=0.0; within=0.0
        for g in np.unique(gtr):
            xg = x[gtr==g]
            between += len(xg)*(xg.mean()-overall)**2
            within += ((xg-xg.mean())**2).sum()
        w[j] = between/(within/len(x)+1e-6)
    w = w/w.sum()
    gtr2, gte2 = vote_links(Ztr*w, Zte*w, seed, maps=30, size=8, passes=100)
    return gtr2, gte2

def best(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

t0=time.time()
r_c = movement_lab.score(cand, sets=("rqa",), seeds=(1,))
r_b = movement_lab.score(best, sets=("rqa",), seeds=(1,))
print("cand rqa", r_c, "time", time.time()-t0)
print("best rqa", r_b)
```

```
script: scripts/step03.py
exit code: 0   time: 25.17 s
--- stdout ---
cand rqa {'rqa': 0.5694444444444444, 'mean': 0.5694444444444444} time 25.087612628936768
best rqa {'rqa': 0.6319444444444444, 'mean': 0.6319444444444444}

```

## run_python test sqrt-weight variant on rqa+autocorr seed 1

```python
import numpy as np, time, movement_lab
from movement_lab import vote_links

def mk(power):
    def cand(Ztr, Zte, seed):
        Ztr = np.clip(Ztr, -3, 3); Zte = np.clip(Zte, -3, 3)
        gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        w = np.zeros(Ztr.shape[1])
        for j in range(Ztr.shape[1]):
            x = Ztr[:, j]; overall = x.mean(); between=0.0; within=0.0
            for g in np.unique(gtr):
                xg = x[gtr==g]
                between += len(xg)*(xg.mean()-overall)**2
                within += ((xg-xg.mean())**2).sum()
            w[j] = between/(within/len(x)+1e-6)
        w = w**power
        w = w/w.sum()
        return vote_links(Ztr*w, Zte*w, seed, maps=30, size=8, passes=100)
    return cand

t0=time.time()
r_half = movement_lab.score(mk(0.5), sets=("rqa","autocorr"), seeds=(1,))
print("sqrt weights", r_half, "time", time.time()-t0)
```

```
script: scripts/step04.py
exit code: 0   time: 33.43 s
--- stdout ---
sqrt weights {'rqa': 0.6111111111111112, 'autocorr': 0.8888888888888888, 'mean': 0.75} time 33.351473808288574

```

## run_python best baseline on rqa+autocorr seed 1

```python
import numpy as np, time, movement_lab
from movement_lab import vote_links

def best(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

t0=time.time()
r_b = movement_lab.score(best, sets=("rqa","autocorr"), seeds=(1,))
print("best", r_b, "time", time.time()-t0)
```

```
script: scripts/step05.py
exit code: 0   time: 15.72 s
--- stdout ---
best {'rqa': 0.6319444444444444, 'autocorr': 0.8981481481481481, 'mean': 0.7650462962962963} time 15.646442890167236

```

## score two-pass vote_links with sqrt of between/within variance feature weights from first pass

```python
import numpy as np
from movement_lab import vote_links


def _weights(Z, gtr, power):
    w = np.zeros(Z.shape[1])
    for j in range(Z.shape[1]):
        x = Z[:, j]
        overall = x.mean()
        between = 0.0
        within = 0.0
        for g in np.unique(gtr):
            xg = x[gtr == g]
            if len(xg) == 0:
                continue
            between += len(xg) * (xg.mean() - overall) ** 2
            within += ((xg - xg.mean()) ** 2).sum()
        w[j] = between / (within / len(x) + 1e-6)
    w = w ** power
    return w / w.sum()


def cluster(Ztr, Zte, seed):
    Ztr = np.clip(Ztr, -3, 3)
    Zte = np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    w = _weights(Ztr, gtr, 0.5)
    return vote_links(Ztr * w, Zte * w, seed, maps=30, size=8, passes=100)
```

```
mean 0.8792, best so far 0.8944 on the same seeds: -0.0153 (standard error 0.0029; children better / worse: 7 / 31)
  rqa       0.6088  (-0.0289)
  autocorr  0.8947  (-0.0116)
  spectr    0.9769  (-0.0046)
  mix       0.9572  (-0.0208)
  tsfresh   0.9583  (-0.0104)
time 48.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed idea: clip features, run vote_links (30 maps, size 8, 100 passes) once, compute per-column between-group/within-group variance ratio from the first pass's training groups, raise it to a power, normalize, and re-run vote_links on the re-weighted features. Tested the raw ratio on rqa (0.569 vs best 0.632) and a tempered sqrt ratio locally; the sqrt variant was submitted to the fixed scorer: mean 0.8792 vs best 0.8944 (−0.0153, SE 0.0029), worse on every set (rqa −0.029, mix −0.021, autocorr −0.012, tsfresh −0.010, spectr −0.005). Most likely reason: the first-pass groups are noisy (especially on the weak rqa set), so the variance-ratio weights amplify features that only spuriously align with the rough grouping; re-weighting distorts the distance geometry the map relies on and discards genuinely informative but low-ratio features. Guess: the ensemble's own averaging already handles noisy features, so supervised-style re-weighting from an unsupervised grouping only adds noise.
