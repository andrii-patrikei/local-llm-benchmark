# Restandardize features after clipping

After clipping both arrays to [-3,3], compute each training column's mean and standard deviation on the clipped values, then transform both arrays with (Z-m)/s; use a scale of 1 wherever s is zero. Call vote_links with maps=30, size=8, passes=100 unchanged.

Why: Clipping shrinks the variances of the heaviest-tailed columns, effectively downweighting features that may still carry task signal. Restandardizing restores comparable influence to all 27 features without changing the ensemble.

## run_python inspect vote_links signature/source

```python
import inspect, movement_lab
print(inspect.signature(movement_lab.vote_links))
print(inspect.getsource(movement_lab.vote_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.12 s
--- stdout ---
(Ztr, Zte, seed, maps=10, size=5, passes=200)
def vote_links(Ztr, Zte, seed, maps=10, size=5, passes=200):
    """Several short robust maps vote: two segments are alike if the maps put them into the
    same node or into linked nodes. Then spectral clustering of the segments."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)      # test rows, same space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


```

## run_python runtime and group count of restandardize variant

```python
import numpy as np, movement_lab, time

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    m = Ztr.mean(0); s = Ztr.std(0); s = np.where(s > 1e-12, s, 1.0)
    Ztr = (Ztr - m) / s; Zte = (Zte - m) / s
    return movement_lab.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, ch = movement_lab.load("autocorr")
# mimic scorer: take one fold as test
folds = movement_lab.folds(ch, 1)
te = folds[0]
tr = [i for i in range(len(X)) if i not in set(te)]
Ztr0, Zte0 = movement_lab.standardize(X[tr], X[te])
t=time.time()
gtr, gte = cluster(Ztr0, Zte0, 1)
print(time.time()-t, len(set(gtr)), len(set(gte)), movement_lab.hits(gtr,gte,y[tr],y[te]))
```

```
script: scripts/step02.py
exit code: 0   time: 2.25 s
--- stdout ---
2.116738796234131 7 7 [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]

```

## run_python quick local comparison best vs variant

```python
import numpy as np, movement_lab
from movement_lab import vote_links

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def variant(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    m = Ztr.mean(0); s = Ztr.std(0); s=np.where(s>1e-12,s,1.0)
    return vote_links((Ztr-m)/s, (Zte-m)/s, seed, maps=30, size=8, passes=100)

for name in movement_lab.SETS[:2]:
    X,y,ch = movement_lab.load(name)
    folds = movement_lab.folds(ch,1)
    for f in folds[:2]:
        te=set(f); tr=[i for i in range(len(X)) if i not in te]
        Ztr0,Zte0 = movement_lab.standardize(X[tr],X[te])
        a=np.array(best(Ztr0,Zte0,1)[1]); b=np.array(variant(Ztr0,Zte0,1)[1])
        print(name, f"{a.shape[0]}", np.mean(movement_lab.hits(a,y[te],y[te],y[te])), np.mean(movement_lab.hits(b,y[te],y[te],y[te])))
```

```
script: scripts/step03.py
exit code: 1   time: 0.19 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_285/scripts/step03.py", line 18, in <module>
    Ztr0,Zte0 = movement_lab.standardize(X[tr],X[te])
                                               ~^^^^
IndexError: only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer or boolean arrays are valid indices

```

## run_python inspect fold structure

```python
import movement_lab
X,y,ch = movement_lab.load("autocorr")
f = movement_lab.folds(ch,1)[0]
print(type(f), type(f[0]) if hasattr(f,'__getitem__') else None)
print(f[:5] if hasattr(f,'__getitem__') else f)
```

```
script: scripts/step04.py
exit code: 0   time: 0.13 s
--- stdout ---
<class 'numpy.ndarray'> <class 'numpy.int64'>
[24 25 26 27 28]

```

## run_python local comparison best vs variant

```python
import numpy as np, movement_lab
from movement_lab import vote_links

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def variant(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    m = Ztr.mean(0); s = Ztr.std(0); s=np.where(s>1e-12,s,1.0)
    return vote_links((Ztr-m)/s, (Zte-m)/s, seed, maps=30, size=8, passes=100)

for name in ("autocorr","rqa"):
    X,y,ch = movement_lab.load(name)
    for f in movement_lab.folds(ch,1)[:3]:
        te=[int(i) for i in f]; teset=set(te); tr=[i for i in range(len(X)) if i not in teset]
        Ztr0,Zte0 = movement_lab.standardize(X[tr],X[te])
        a=np.array(best(Ztr0,Zte0,1)[1]); b=np.array(variant(Ztr0,Zte0,1)[1])
        print(name, len(te), round(float(np.mean(a==y[te])),3), round(float(np.mean(b==y[te])),3))
```

```
script: scripts/step05.py
exit code: 0   time: 23.63 s
--- stdout ---
autocorr 48 0.146 0.271
autocorr 48 0.125 0.0
autocorr 48 0.229 0.229
rqa 48 0.167 0.021
rqa 48 0.062 0.125
rqa 48 0.0 0.021

```

## score best.py plus restandardization of clipped arrays

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    m = Ztr.mean(0)
    s = Ztr.std(0)
    s = np.where(s > 1e-12, s, 1.0)
    Ztr = (Ztr - m) / s
    Zte = (Zte - m) / s
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8940, best so far 0.8944 on the same seeds: -0.0005 (standard error 0.0023; children better / worse: 15 / 16)
  rqa       0.6238  (-0.0139)
  autocorr  0.9086  (+0.0023)
  spectr    0.9873  (+0.0058)
  mix       0.9780  (+0.0000)
  tsfresh   0.9722  (+0.0035)
time 36.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built best.py + restandardization: after clipping Ztr/Zte to [-3,3], each training column's mean and sd are recomputed on the clipped values and both arrays are rescaled by them (scale 1 where sd is 0); vote_links(maps=30, size=8, passes=100) unchanged. The scorer gives mean 0.8940 vs best 0.8944 on the same seeds (-0.0005, SE 0.0023, 15 children better / 16 worse): per set rqa -0.014, autocorr +0.002, spectr +0.006, mix 0.000, tsfresh +0.004 — all inside seed noise. Conclusion: the idea is neutral, not an improvement. Most likely reason (guess): the ensemble's similarity is built from map-node votes and spectral clustering on a nearly-normalized graph, so a uniform rescaling of the columns changes the distances only slightly and the heavy-tailed columns, even after clipping, still dominate the Manhattan distances in the way the ensemble expects; the only visible effect is a slight loss on the weak rqa set, where the rescaling amplifies the few remaining outlier coordinates.
