# Robust scale before clipping

For each training column, compute its median m and interquartile range IQR, then transform both arrays as (Z-m)/(IQR/1.349), clipping the result to [-3,3]. If IQR is zero, retain that column’s original standard deviation as the scale.

Why: Mean/sd scaling lets a few extreme segments inflate a column’s sd and compress its typical values. Median/IQR scaling gives typical segments comparable influence while preserving their ordering.

## run_python Check robust rescale effect and baseline timing

```python
import numpy as np
from movement_lab import load, standardize, score
import time

# quick check: does robust rescaling change things much vs plain clip?
X, y, child = load("autocorr")
Z, _ = standardize(X, X[:0]) if False else (None, None)
from movement_lab import folds
# mimic what scorer does
Zall = None
import movement_lab as ml
# use internal: just standardize all rows then split? scorer standardizes with train stats.
Ztr_raw, _ = X[:100], None
Z = standardize(X[:100], X[100:])
m = np.median(Z, axis=0)
q1, q3 = np.percentile(Z, [25,75], axis=0)
scale = (q3-q1)/1.349
sd = Z.std(axis=0)
scale = np.where(scale>1e-12, scale, sd)
A = np.clip((Ztr_raw if False else Z - m)/scale, -3, 3)
print("sd stats: mean sd", sd.mean(), "median scale", np.median(scale))
print("max |clip effect| frac A clipped:", np.mean(np.abs(Z)>3), "B clipped:", np.mean(np.abs(A)>3))

t0=time.time()
res = score(lambda Ztr, Zte, seed: __import__('numpy').clip(Ztr,-3,3), sets=("autocorr",), seeds=(1,))
print("clip-only timing", time.time()-t0, res)
```

```
script: scripts/step01.py
exit code: 1   time: 0.1 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_411/scripts/step01.py", line 15, in <module>
    m = np.median(Z, axis=0)
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/lib/_function_base_impl.py", line 4000, in median
    return _ureduce(a, func=_median, keepdims=keepdims, axis=axis, out=out,
                    overwrite_input=overwrite_input)
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/lib/_function_base_impl.py", line 3854, in _ureduce
    a = np.asanyarray(a)
ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after 1 dimensions. The detected shape was (2,) + inhomogeneous part.

```

## run_python Compare robust rescale + clip vs plain clip on autocorr, seed 1

```python
import numpy as np, time
from movement_lab import load, standardize, score

X, y, child = load("autocorr")
# split like a fold
Ztr_raw, Zte_raw = X[:100], X[100:]
Ztr, Zte = standardize(Ztr_raw, Zte_raw)
m = np.median(Ztr, axis=0)
q1, q3 = np.percentile(Ztr, [25,75], axis=0)
scale = (q3-q1)/1.349
sd = Ztr.std(axis=0)
scale = np.where(scale>1e-12, scale, sd)
A = np.clip((Ztr-m)/scale, -3, 3)
B = np.clip((Zte-m)/scale, -3, 3)
print("clip frac before: tr %.3f te %.3f; after: tr %.3f te %.3f" % (
    np.mean(np.abs(Ztr)>3), np.mean(np.abs(Zte)>3),
    np.mean(np.abs(A)>3), np.mean(np.abs(B)>3)))
print("scale/sd ratio: median %.2f min %.2f max %.2f" % (
    np.median(scale/sd), (scale/sd).min(), (scale/sd).max()))

t0=time.time()
res1 = score(lambda Ztr, Zte, seed: np.clip(Ztr,-3,3), sets=("autocorr",), seeds=(1,))
t1=time.time()
def rob(Ztr, Zte, seed):
    Ztr = np.asarray(Ztr); Zte = np.asarray(Zte)
    m = np.median(Ztr, axis=0)
    q1,q3 = np.percentile(Ztr,[25,75],axis=0)
    s = (q3-q1)/1.349
    sd = Ztr.std(axis=0)
    s = np.where(s>1e-12, s, sd)
    A = np.clip((Ztr-m)/s,-3,3); B = np.clip((Zte-m)/s,-3,3)
    from movement_lab import vote_links
    return vote_links(A, B, seed, maps=30, size=8, passes=100)
res2 = score(rob, sets=("autocorr",), seeds=(1,))
print("clip-only:", res1, "%.1fs"%(time.time()-t0))
print("robust  :", res2, "%.1fs"%(time.time()-t1))
```

```
script: scripts/step02.py
exit code: 1   time: 0.18 s
--- stdout ---
clip frac before: tr 0.003 te 0.007; after: tr 0.000 te 0.000
scale/sd ratio: median 1.11 min 0.73 max 1.28

--- stderr ---
multiprocessing.pool.RemoteTraceback: 
"""
Traceback (most recent call last):
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 125, in worker
    result = (True, func(*args, **kwds))
                    ~~~~^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 48, in mapstar
    return list(map(*args))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_411/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_411/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
TypeError: hits() takes 4 positional arguments but 386 were given
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_411/scripts/step02.py", line 22, in <module>
    res1 = score(lambda Ztr, Zte, seed: np.clip(Ztr,-3,3), sets=("autocorr",), seeds=(1,))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_411/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
TypeError: hits() takes 4 positional arguments but 386 were given

```

## run_python Compare clip-only vs robust rescale on autocorr, seeds 1-2

```python
import numpy as np, time
from movement_lab import score, vote_links

def cliponly(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

def rob(Ztr, Zte, seed):
    Ztr = np.asarray(Ztr, float); Zte = np.asarray(Zte, float)
    m = np.median(Ztr, axis=0)
    q1, q3 = np.percentile(Ztr, [25,75], axis=0)
    s = (q3-q1)/1.349
    sd = Ztr.std(axis=0)
    s = np.where(s>1e-12, s, sd)
    return vote_links(np.clip((Ztr-m)/s,-3,3), np.clip((Zte-m)/s,-3,3), seed, maps=30, size=8, passes=100)

t0=time.time(); r1 = score(cliponly, sets=("autocorr",), seeds=(1,2)); t1=time.time()
print("clip-only:", r1, "%.0fs"%(t1-t0))
t0=time.time(); r2 = score(rob, sets=("autocorr",), seeds=(1,2)); t1=time.time()
print("robust  :", r2, "%.0fs"%(t1-t0))
```

```
script: scripts/step03.py
exit code: 0   time: 51.42 s
--- stdout ---
clip-only: {'autocorr': 0.9016203703703703, 'mean': 0.9016203703703703} 26s
robust  : {'autocorr': 0.9097222222222222, 'mean': 0.9097222222222222} 25s

```

## score Median/IQR rescaling of columns before clipping, then vote_links as in best

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr = np.asarray(Ztr, dtype=float)
    Zte = np.asarray(Zte, dtype=float)
    m = np.median(Ztr, axis=0)
    q1, q3 = np.percentile(Ztr, [25, 75], axis=0)
    s = (q3 - q1) / 1.349
    sd = Ztr.std(axis=0)
    s = np.where(s > 1e-12, s, sd)
    s = np.where(s > 1e-12, s, 1.0)
    A = np.clip((Ztr - m) / s, -3, 3)
    B = np.clip((Zte - m) / s, -3, 3)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)
```

```
mean 0.8940, best so far 0.8944 on the same seeds: -0.0005 (standard error 0.0039; children better / worse: 17 / 25)
  rqa       0.6146  (-0.0231)
  autocorr  0.9074  (+0.0012)
  spectr    0.9838  (+0.0023)
  mix       0.9838  (+0.0058)
  tsfresh   0.9803  (+0.0116)
time 40.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea: replace the plain clip with a robust rescale before clipping. Each training column is re-centered on its median and re-scaled by IQR/1.349 (falling back to the sd when the IQR is zero), both arrays are clipped to [-3,3], and the rest of the pipeline (30 maps of size 8, vote_links) is untouched from best.py.

Scores (scorer, same seeds as the best 0.8944): mean 0.8940, i.e. -0.0005, well inside the ~0.005 seed noise — no improvement. Per set: rqa -0.0231 (clearly worse), autocorr +0.0012, spectr +0.0023, mix +0.0058, tsfresh +0.0116 (all within noise).

Most likely reason: after the scorer's mean/sd standardization the IQR/1.349 scale is already close to the sd (median ratio ~1.1, range 0.73-1.28 in my check), so the rescale is mild, and almost nothing is clipped either way (clip fraction 0.003-0.007 before, ~0 after). The heavy tails are not meaningfully tamed, so the map geometry barely changes; the one visible effect is a small shift in the weak rqa set that hurt there. The idea neither rescues outliers nor helps the strong sets — verdict: neutral, do not adopt.
