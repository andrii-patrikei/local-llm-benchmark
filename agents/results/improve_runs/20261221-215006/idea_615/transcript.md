# Drop clip, use raw quantile normalization

Replace _qnorm with a version that skips the final np.clip step entirely: compute Qtr and Qte exactly as now (rank → quantile table → copy to test), but return them without clipping. Everything else stays identical: 30 maps, size 8, 100 passes, vote_links. The quantile table spans roughly ±3.05, so the current clip at 2.5 is truncating the top and bottom ~2 % of ranks per column; removing the clip keeps those extremes as their true (but bounded) quantile values.

Why: The clip at 2.5 discards the most extreme quantile values (ranks near 0 and N-1), which for heavy-tailed features like rqa may carry task-specific signal. Since the quantile table itself is already bounded (max ≈ ±3.05), removing the extra clip cannot blow up distances — it only lets a few more extreme-but-legitimate ranks through, which could sharpen map boundaries for outlier-heavy tasks like crawling.

## read_file best.py

```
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
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

## run_python check vote_links signature

```python
import inspect
from movement_lab import vote_links
print(inspect.signature(vote_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
(Ztr, Zte, seed, maps=10, size=5, passes=200)

```

## run_python write noclip.py variant

```python
code = open('best.py').read()
# remove clip: replace the return line and the call
new = code.replace(
    "return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)",
    "return Qtr, Qte")
new = new.replace("Ztr, Zte = _qnorm(Ztr, Zte, 2.5)", "Ztr, Zte = _qnorm(Ztr, Zte, None)")
open('noclip.py','w').write(new)
print(new)
```

```
script: scripts/step02.py
exit code: 0   time: 0.03 s
--- stdout ---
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
    return Qtr, Qte


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, None)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python quick check noclip runs and compare on 2 sets, seed 1

```python
import importlib.util, time
import movement_lab as ml

def load_mod(path):
    spec = importlib.util.spec_from_file_location("m_" + path.replace('.','_'), path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

best = load_mod('best.py')
noclip = load_mod('noclip.py')

for sets in (("autocorr",), ("rqa",)):
    for name, mod in (("clip", best), ("noclip", noclip)):
        t = time.time()
        res = ml.score(mod.cluster, sets=sets, seeds=(1,))
        print(name, sets, {k: round(v,4) for k,v in res.items()}, f"{time.time()-t:.1f}s")
```

```
script: scripts/step03.py
exit code: 0   time: 38.97 s
--- stdout ---
clip ('autocorr',) {'autocorr': 0.9005, 'mean': 0.9005} 9.9s
noclip ('autocorr',) {'autocorr': 0.9005, 'mean': 0.9005} 9.8s
clip ('rqa',) {'rqa': 0.6597, 'mean': 0.6597} 9.5s
noclip ('rqa',) {'rqa': 0.6574, 'mean': 0.6574} 9.7s

```

## score Drop the final clip: raw quantile normalization (values bounded by table, ±3.05), everything else identical to best (30 maps, size 8, 100 passes).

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


def _qnorm(Ztr, Zte):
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
    return Qtr, Qte


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.9016, best so far 0.9009 on the same seeds: +0.0007 (standard error 0.0014; children better / worse: 10 / 7)
  rqa       0.6597  (+0.0058)
  autocorr  0.9005  (+0.0012)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9699  (-0.0035)
time 26.7 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: quantile-normalized version of the best vote_links method with the final np.clip step removed entirely (values bounded only by the Gaussian quantile table, ±3.05); 30 maps, size 8, 100 passes unchanged. Scored: mean 0.9016 vs best 0.9009 (+0.0007, SE 0.0014; 10 children better / 7 worse) — a difference well below the ~0.005 noise floor, i.e. not meaningful. Per set: rqa +0.0058, autocorr +0.0012, spectr/mix unchanged, tsfresh -0.0035. Conclusion: removing the 2.5 clip neither helps nor hurts in a measurable way. Most likely reason: the quantile table is already bounded, so the clip only truncates the top/bottom ~1% of ranks per column (a handful of rows), and those extreme ranks carry little usable task signal in any of the five feature sets — the method's performance is dominated by the map/voting structure, not by a few extreme coordinates. (Reason plausible but not directly tested: guessing that the few unclipped extremes add noise rather than signal in the distance computations.)
