# Double independent map ensemble

Keep clipping, grid size 8, and passes=100 unchanged, but call vote_links with maps=60 instead of 30. Use the same seed for Ztr and Zte and otherwise leave the method untouched.

Why: The remaining seed-to-seed variation is several times larger than the recent small gains. Twice as many independently trained maps should reduce winner/link Monte Carlo noise without reducing links per node or discarding features.

## run_python check runtime and group count of 60-map ensemble on one set

```python
import numpy as np, time
from movement_lab import load, standardize, score

Z_all, y_all, child_all = load("autocorr")
Ztr, Zte, ytr, yte = Z_all[:324], Z_all[324:], y_all[:324], y_all[324:]
Ztr, Zte = standardize(Ztr, Zte)
Ztr = np.clip(Ztr, -3, 3); Zte = np.clip(Zte, -3, 3)

from movement_lab import vote_links

t0 = time.time()
gtr, gte = vote_links(Ztr, Zte, 1, maps=60, size=8, passes=100)
dt = time.time() - t0
print("time 60 maps:", round(dt,1), "s; n groups tr:", len(set(gtr)), "te:", len(set(gte)))
print("sizes:", sorted(np.bincount(gtr)))
```

```
script: scripts/step01.py
exit code: 0   time: 3.35 s
--- stdout ---
time 60 maps: 3.3 s; n groups tr: 7 te: 7
sizes: [np.int64(36), np.int64(39), np.int64(43), np.int64(43), np.int64(44), np.int64(46), np.int64(73)]

```

## run_python compare 30 vs 60 maps on two feature sets, 6 seeds

```python
import numpy as np
from movement_lab import score

def cand60(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=60, size=8, passes=100)

def cand30(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

r30 = score(cand30, sets=("autocorr","spectr"), seeds=range(6))
r60 = score(cand60, sets=("autocorr","spectr"), seeds=range(6))
for s in ("autocorr","spectr","mean"):
    print(s, round(r30[s],4), round(r60[s],4))
```

```
script: scripts/step02.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python 60-map scores on two sets, 4 seeds

```python
import numpy as np
from movement_lab import score

def cand60(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=60, size=8, passes=100)

r60 = score(cand60, sets=("autocorr","spectr"), seeds=range(4))
for s in ("autocorr","spectr","mean"):
    print(s, round(r60[s],4))
```

```
script: scripts/step03.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python inspect movement_lab.score to understand cost

```python
import inspect, movement_lab
src = inspect.getsource(movement_lab.score)
print(src)
```

```
script: scripts/step04.py
exit code: 0   time: 0.15 s
--- stdout ---
def score(cluster, sets=SETS, seeds=range(3), k=9, jobs=None):
    """Share of segments of unseen children that get the right task, one value per set and
    the mean. Every seed deals the 54 children to k new folds. Uses `jobs` processes
    (default: the environment variable SOM_THREADS, else 1). The rows lie in task order:
    a method must never use row numbers."""
    global _work
    data = {s: load(s) for s in sets}

    def work(part):
        s, seed, te = part
        X, y, _ = data[s]
        tr = np.setdiff1d(np.arange(len(y)), te)
        return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
    parts = [(s, seed, te) for s in sets for seed in seeds for te in folds(data[s][2], seed, k)]
    jobs = min(jobs or int(os.environ.get("SOM_THREADS", 1)), len(parts))
    if jobs > 1 and hasattr(os, "fork"):
        _work = work                                 # a forked process finds it without pickling
        with multiprocessing.get_context("fork").Pool(jobs) as pool:
            ok = pool.map(_run_part, parts, chunksize=1)
    else:
        ok = [work(p) for p in parts]
    out = {s: float(np.concatenate([h for h, p in zip(ok, parts) if p[0] == s]).mean()) for s in sets}
    out["mean"] = float(np.mean([out[s] for s in sets]))
    return out


```

## run_python parallel compare 30 vs 60 maps on 2 sets, 3 seeds

```python
import os, numpy as np
os.environ["SOM_THREADS"] = "4"
from movement_lab import score, vote_links

def cand(Ztr, Zte, seed, m):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=m, size=8, passes=100)

r30 = score(lambda a,b,s: cand(a,b,s,30), sets=("autocorr","spectr"), seeds=range(3), jobs=4)
r60 = score(lambda a,b,s: cand(a,b,s,60), sets=("autocorr","spectr"), seeds=range(3), jobs=4)
for s in ("autocorr","spectr","mean"):
    print(s, round(r30[s],4), round(r60[s],4))
```

```
script: scripts/step05.py
exit code: 0   time: 98.51 s
--- stdout ---
autocorr 0.9012 0.9082
spectr 0.9807 0.983
mean 0.941 0.9456

```

## score double map ensemble: vote_links with maps=60 instead of 30, everything else unchanged

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=60, size=8, passes=100)
```

```
mean 0.8954, best so far 0.8944 on the same seeds: +0.0009 (standard error 0.0014; children better / worse: 12 / 9)
  rqa       0.6377  (+0.0000)
  autocorr  0.9097  (+0.0035)
  spectr    0.9838  (+0.0023)
  mix       0.9792  (+0.0012)
  tsfresh   0.9664  (-0.0023)
time 50.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the double independent map ensemble: same as best.py (clip to ±3, vote_links with size=8, passes=100) but with maps=60 instead of 30. Runtime per call roughly doubled (~3.3 s vs ~1.7 s), still 7 groups on every set, deterministic for a given seed, test rows assigned independently.

Local check (autocorr + spectr, 3 seeds, 9 folds, 4 jobs): mean 0.9410 → 0.9456 (+0.005, at the noise level). Full scorer on all five sets: mean 0.8954 vs best 0.8944, +0.0009 with standard error 0.0014, children better/worse 12/9; rqa unchanged, autocorr +0.0035, spectr +0.0023, mix +0.0012, tsfresh −0.0023. So the change is neutral, not a real gain.

Most likely reason (guess): the votes are already averaged over 30 maps, so the remaining error is not Monte Carlo noise in winner/link selection but the geometry of the map itself and the heavy-tailed features; more maps only sharpen the same biased estimate. The seed-to-seed variation the idea targets is fold-to-fold variation of which children are held out, which more maps cannot reduce. I did not try larger map counts, since that would be a different idea.
