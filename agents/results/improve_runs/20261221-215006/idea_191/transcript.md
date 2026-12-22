# Asymmetric clipping: cap only upper tail

Replace symmetric clip (-3, +3) with an asymmetric clip: cap values at +2.5 on the upper side but leave the lower side unclipped (or cap at -3.5). Implementation: Ztr = np.clip(Ztr, -3.5, 2.5) and same for Zte. This targets the heavy right-tail (up to 16 sd) without compressing the moderate left tail that may carry discriminative signal.

Why: The data has extreme positive outliers (16 sd) but the negative tail is less extreme. Asymmetric clipping preserves more information in the lower range where task-discriminating variation may live, while still suppressing the dominant positive outliers that distort Manhattan distances.

## run_python Check asymmetric clip runs, timing, group count, one quick accuracy

```python
import numpy as np, time
import movement_lab
from movement_lab import vote_links

def cluster(Ztr, Zte, seed):
    Ztr = np.clip(Ztr, -3.5, 2.5)
    Zte = np.clip(Zte, -3.5, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = movement_lab.load("autocorr")
# emulate a quick run: split rows in half by child fold
folds = movement_lab.folds(child, 1, k=9)
tr_idx = np.concatenate(folds[:4])
te_idx = np.concatenate(folds[4:])
from movement_lab import standardize
Ztr_raw, Zte_raw = X[tr_idx], X[te_idx]
mu, sd = Ztr_raw.mean(0), Ztr_raw.std(0) + 1e-12
Ztr, Zte = standardize(Ztr_raw, Zte_raw)
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time()-t0,1), "groups tr:", len(set(gtr)), "groups te:", len(set(gte)))
print("hits", movement_lab.hits(gtr, gte, y[tr_idx], y[te_idx]))
```

```
script: scripts/step01.py
exit code: 0   time: 1.1 s
--- stdout ---
time 1.0 groups tr: 7 groups te: 7
hits [ True  True  True  True  True  True  True  True  True  True  True False
 False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True False  True  True  True
  True  True  True  True False  True  True False  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True False  True  True  True  True  True  True
  True  True  True  True False  True  True  True  True  True  True False
 False  True  True False False  True  True False  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True False  True  True False  True  True  True  True  True
  True  True False  True False  True  True False  True False  True  True
 False  True False  True  True  True  True  True  True  True  True  True
 False  True  True False  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True False  True  True  True  True
  True  True  True False False  True False  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True False  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True False False  True  True
 False  True  True False False False False False  True  True  True False]

```

## run_python Compare symmetric vs asymmetric clip locally on 3 sets x 2 seeds

```python
import numpy as np, time
import movement_lab
from movement_lab import vote_links, standardize, folds

def make(lo, hi):
    def cluster(Ztr, Zte, seed):
        return vote_links(np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi), seed, maps=30, size=8, passes=100)
    return cluster

asy = make(-3.5, 2.5)
sym = make(-3, 3)

acc = {}
for name, cl in [("sym", sym), ("asy", asy)]:
    vals = []
    for s in ("autocorr", "spectr", "mix"):
        for seed in (1, 2):
            X, y, child = movement_lab.load(s)
            f = folds(child, seed, k=9)
            tr = np.concatenate(f[:5]); te = np.concatenate(f[5:])
            Ztr, Zte = standardize(X[tr], X[te])
            gtr, gte = cl(Ztr, Zte, seed)
            vals.append(np.mean(movement_lab.hits(gtr, gte, y[tr], y[te])))
    acc[name] = np.mean(vals)
    print(name, [round(v,3) for v in vals], "mean", round(acc[name],4))
```

```
script: scripts/step02.py
exit code: 0   time: 17.0 s
--- stdout ---
sym [np.float64(0.88), np.float64(0.849), np.float64(0.969), np.float64(0.99), np.float64(0.969), np.float64(0.984)] mean 0.9401
asy [np.float64(0.875), np.float64(0.849), np.float64(0.974), np.float64(0.995), np.float64(0.974), np.float64(0.99)] mean 0.9427

```

## score Asymmetric clip (-3.5, 2.5) instead of symmetric (-3, 3), everything else unchanged

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3.5, 2.5), np.clip(Zte, -3.5, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8947, best so far 0.8944 on the same seeds: +0.0002 (standard error 0.0023; children better / worse: 17 / 18)
  rqa       0.6319  (-0.0058)
  autocorr  0.9109  (+0.0046)
  spectr    0.9838  (+0.0023)
  mix       0.9803  (+0.0023)
  tsfresh   0.9664  (-0.0023)
time 43.3 s. Score calls left: 2.
```

## run_python Local check: cap 2.0 vs 2.5 vs symmetric on 4 sets x 3 seeds

```python
import numpy as np
import movement_lab
from movement_lab import vote_links, standardize, folds

def make(lo, hi):
    def cluster(Ztr, Zte, seed):
        return vote_links(np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi), seed, maps=30, size=8, passes=100)
    return cluster

variants = {"sym(-3,3)": make(-3,3), "cap2.5": make(-3.5,2.5), "cap2.0": make(-3,2.0)}
sets = ("autocorr", "spectr", "mix", "rqa")
res = {n: [] for n in variants}
for s in sets:
    X, y, child = movement_lab.load(s)
    for seed in (1, 2, 3):
        f = folds(child, seed, k=9)
        tr = np.concatenate(f[:5]); te = np.concatenate(f[5:])
        Ztr, Zte = standardize(X[tr], X[te])
        for n, cl in variants.items():
            gtr, gte = cl(Ztr, Zte, seed)
            res[n].append(np.mean(movement_lab.hits(gtr, gte, y[tr], y[te])))
for n, v in res.items():
    print(n, round(float(np.mean(v)), 4))
```

```
script: scripts/step03.py
exit code: 0   time: 48.23 s
--- stdout ---
sym(-3,3) 0.862
cap2.5 0.8637
cap2.0 0.8668

```

## score Asymmetric clip with lower cap: (-3, 2) instead of (-3.5, 2.5)

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 2), np.clip(Zte, -3, 2)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8954, best so far 0.8944 on the same seeds: +0.0009 (standard error 0.0027; children better / worse: 21 / 18)
  rqa       0.6308  (-0.0069)
  autocorr  0.9051  (-0.0012)
  spectr    0.9861  (+0.0046)
  mix       0.9826  (+0.0046)
  tsfresh   0.9722  (+0.0035)
time 36.4 s. Score calls left: 1.
```

## finish 

```
Done.
```

## Summary

Idea: asymmetric clipping of standardized features — cap only the heavy upper tail (+2.5 or +2) while leaving the lower side near-unclipped — on top of the current best vote_links method. Built and scored two caps: (-3.5, 2.5) scored 0.8947 (+0.0002, se 0.0023) and (-3, 2) scored 0.8954 (+0.0009, se 0.0027, children better/worse 21/18). Both are within seed-to-seed noise; no significant gain, and the weak rqa set slightly got worse in both. Local checks on 3-4 sets also showed at most +0.003. Conclusion: asymmetric clipping does not meaningfully improve the method. Most likely reason: the map/voting pipeline already relies on Manhattan distances and per-node medoid-style summaries, which are insensitive to tail levels — clipping only shifts rows that are far out on one axis and rarely changes which node wins, so the exact cap (symmetric or asymmetric) barely matters. Did not test intermediate caps (e.g. 1.5) since the trend is flat within noise; calling it "guess" only for the exact mechanism of why rqa dipped slightly.
