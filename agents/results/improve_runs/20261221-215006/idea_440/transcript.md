# Train maps on quantile-transformed features only

Replace the fixed ±3 clip with the empirical-quantile transform applied only inside the 30 ensemble maps. Specifically, for each column compute the empirical CDF from training rows, transform both Ztr and Zte through inverse-normal-CDF, then train the 30 maps and read groups using vote_links logic on the transformed arrays. Return the groups without any additional nearest-neighbor correction.

Why: The quantile transform removes heavy-tail distortion from the map training itself, so each of the 30 maps produces cleaner link structures; averaging these cleaner links should sharpen the co-association before spectral reading.

## run_python Inspect movement_lab API and vote_links source

```python
import movement_lab
print([x for x in dir(movement_lab) if not x.startswith('_')])
import inspect
print(inspect.signature(movement_lab.vote_links))
print(inspect.getsource(movement_lab.vote_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']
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

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python Implement quantile transform + vote_links, quick test on autocorr

```python
import numpy as np
from movement_lab import score

def _ndtri(p):
    # Acklam's inverse normal CDF, vectorized
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1-1e-9)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518670781e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447163602121096e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964776063624e-01, -2.400758608854067e-02,
         -2.549732539343734e-03, 4.374664141464968e-06, 2.938163974346506e-07]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e-02,
         3.754408661907416e-04]
    plow, phigh = 0.02425, 1-0.02425
    q = np.empty_like(p); out = np.empty_like(p)
    lo = p < plow
    q[lo] = np.sqrt(-2*np.log(p[lo]))
    out[lo] = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    hi = p > phigh
    q[hi] = np.sqrt(-2*np.log(1-p[hi]))
    out[hi] = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    mid = ~lo & ~hi
    q[mid] = p[mid]-0.5
    r = q[mid]*q[mid]
    out[mid] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q[mid] / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    return out

def qtransform(Ztr, Zte):
    n, d = Ztr.shape
    Zq = np.empty_like(Ztr)
    for j in range(d):
        col = Ztr[:, j]
        s = np.sort(col)
        # training: rank of each element (average ties) -> F = (rank-0.5)/n
        order = np.argsort(col, kind='stable')
        ranks = np.empty(n)
        ranks[order] = np.arange(1, n+1)
        # handle ties by averaging
        F = np.empty(n)
        # simple approach: F = (ranks)/n mapped into (0,1)
        F = (ranks - 0.5)/n
        Zq[:, j] = _ndtri(F)
        # test: empirical CDF via searchsorted midpoints
        x = Zte[:, j]
        left = np.searchsorted(s, x, side='left')
        right = np.searchsorted(s, x, side='right')
        Ft = ((left + right)*0.5 + 0.5)/n
        Zq_te = None
        yield_placeholder = None
        # store
        Zte_q = _ndtri(Ft)
        globals().setdefault('_qte', [])
        _qte.append(Zte_q)
    return Zq

def qtransform2(Ztr, Zte):
    n, d = Ztr.shape
    Zq = np.empty_like(Ztr)
    Tq = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]
        s = np.sort(col)
        order = np.argsort(col, kind='stable')
        ranks = np.empty(n); ranks[order] = np.arange(1, n+1)
        F = (ranks - 0.5)/n
        Zq[:, j] = _ndtri(F)
        x = Zte[:, j]
        left = np.searchsorted(s, x, side='left')
        right = np.searchsorted(s, x, side='right')
        Ft = ((left + right)*0.5 + 0.5)/n
        Tq[:, j] = _ndtri(Ft)
    return Zq, Tq

def cluster(Ztr, Zte, seed):
    from movement_lab import vote_links
    Zq, Tq = qtransform2(Ztr, Zte)
    return vote_links(Zq, Tq, seed, maps=30, size=8, passes=100)

import movement_lab as ml
X, y, child = ml.load('autocorr')
Z, = ml.standardize(X)
import time
t=time.time()
gtr, gte = cluster(Z, Z, 1)
print('time', time.time()-t, 'groups', len(set(gtr)), len(set(gte)))
res = ml.score(cluster, sets=('autocorr',), seeds=(1,2,3))
print(res)
```

```
script: scripts/step02.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_440/scripts/step02.py", line 82, in <module>
    Z, = ml.standardize(X)
         ~~~~~~~~~~~~~~^^^
TypeError: standardize() missing 1 required positional argument: 'B'

```

## run_python Test quantile-transform vote_links on autocorr

```python
import numpy as np
import movement_lab as ml
from movement_lab import vote_links

def _ndtri(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1-1e-9)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518670781e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447163602121096e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964776063624e-01, -2.400758608854067e-02,
         -2.549732539343734e-03, 4.374664141464968e-06, 2.938163974346506e-07]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e-02,
         3.754408661907416e-04]
    plow, phigh = 0.02425, 1-0.02425
    out = np.empty_like(p)
    lo = p < plow; hi = p > phigh; mid = ~lo & ~hi
    q = np.sqrt(-2*np.log(p[lo]))
    out[lo] = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = np.sqrt(-2*np.log(1-p[hi]))
    out[hi] = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    qq = p[mid]-0.5; r = qq*qq
    out[mid] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*qq / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    return out

def qtransform(Ztr, Zte):
    n, d = Ztr.shape
    Zq = np.empty_like(Ztr); Tq = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]; s = np.sort(col)
        order = np.argsort(col, kind='stable')
        ranks = np.empty(n); ranks[order] = np.arange(1, n+1)
        Zq[:, j] = _ndtri((ranks - 0.5)/n)
        x = Zte[:, j]
        left = np.searchsorted(s, x, side='left'); right = np.searchsorted(s, x, side='right')
        Tq[:, j] = _ndtri(((left + right)*0.5 + 0.5)/n)
    return Zq, Tq

def cluster(Ztr, Zte, seed):
    Zq, Tq = qtransform(Ztr, Zte)
    return vote_links(Zq, Tq, seed, maps=30, size=8, passes=100)

X, y, child = ml.load('autocorr')
Z, Z2 = ml.standardize(X, X)
import time
t=time.time(); gtr, gte = cluster(Z, Z2, 1)
print('time %.1f' % (time.time()-t), 'groups', len(set(gtr)), len(set(gte)))
print(ml.score(cluster, sets=('autocorr',), seeds=(1,2,3)))
```

```
script: scripts/step03.py
exit code: 0   time: 31.25 s
--- stdout ---
time 2.3 groups 7 7
{'autocorr': 0.8996913580246914, 'mean': 0.8996913580246914}

```

## run_python Local comparison new vs best on autocorr and rqa, 5 seeds

```python
import numpy as np
import movement_lab as ml
from movement_lab import vote_links

def _ndtri(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1-1e-9)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518670781e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447163602121096e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964776063624e-01, -2.400758608854067e-02,
         -2.549732539343734e-03, 4.374664141464968e-06, 2.938163974346506e-07]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e-02,
         3.754408661907416e-04]
    plow, phigh = 0.02425, 1-0.02425
    out = np.empty_like(p)
    lo = p < plow; hi = p > phigh; mid = ~lo & ~hi
    q = np.sqrt(-2*np.log(p[lo]))
    out[lo] = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = np.sqrt(-2*np.log(1-p[hi]))
    out[hi] = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    qq = p[mid]-0.5; r = qq*qq
    out[mid] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*qq / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    return out

def qtransform(Ztr, Zte):
    n, d = Ztr.shape
    Zq = np.empty_like(Ztr); Tq = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]; s = np.sort(col)
        order = np.argsort(col, kind='stable')
        ranks = np.empty(n); ranks[order] = np.arange(1, n+1)
        Zq[:, j] = _ndtri((ranks - 0.5)/n)
        x = Zte[:, j]
        left = np.searchsorted(s, x, side='left'); right = np.searchsorted(s, x, side='right')
        Tq[:, j] = _ndtri(((left + right)*0.5 + 0.5)/n)
    return Zq, Tq

def new(Ztr, Zte, seed):
    Zq, Tq = qtransform(Ztr, Zte)
    return vote_links(Zq, Tq, seed, maps=30, size=8, passes=100)

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

import time
for s in ('autocorr','rqa'):
    X, y, ch = ml.load(s)
    Z, Zt = ml.standardize(X, X)
    t=time.time()
    print(s, 'new', ml.score(new, sets=(s,), seeds=(1,2,3,4,5)))
    print(s, 'best', ml.score(best, sets=(s,), seeds=(1,2,3,4,5)), '%.0fs'%(time.time()-t))
```

```
script: scripts/step04.py
exit code: None   time: 120.04 s
--- stdout ---
autocorr new {'autocorr': 0.899074074074074, 'mean': 0.899074074074074}
autocorr best {'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778} 87s

--- stderr ---
TIMEOUT: stopped after 120 s
```

## score quantile (rank->normal) transform of features instead of +-3 clip, then the 30-map vote_links ensemble

```python
import numpy as np
from movement_lab import vote_links


def _ndtri(p):
    """Vectorized inverse normal CDF (Acklam's rational approximation)."""
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518670781e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447163602121096e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964776063624e-01, -2.400758608854067e-02,
         -2.549732539343734e-03, 4.374664141464968e-06, 2.938163974346506e-07]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e-02,
         3.754408661907416e-04]
    plow, phigh = 0.02425, 1 - 0.02425
    out = np.empty_like(p)
    lo = p < plow
    hi = p > phigh
    mid = ~lo & ~hi
    q = np.sqrt(-2 * np.log(p[lo]))
    out[lo] = (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
              ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    q = np.sqrt(-2 * np.log(1 - p[hi]))
    out[hi] = -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    qq = p[mid] - 0.5
    r = qq * qq
    out[mid] = (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * qq / \
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1)
    return out


def _qtransform(Ztr, Zte):
    """Empirical CDF of each training column, mapped through the inverse normal CDF;
    test rows are placed with the same training CDF (midpoint searchsorted)."""
    n, d = Ztr.shape
    Zq = np.empty_like(Ztr)
    Tq = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]
        s = np.sort(col)
        order = np.argsort(col, kind='stable')
        ranks = np.empty(n)
        ranks[order] = np.arange(1, n + 1)
        Zq[:, j] = _ndtri((ranks - 0.5) / n)
        x = Zte[:, j]
        left = np.searchsorted(s, x, side='left')
        right = np.searchsorted(s, x, side='right')
        Tq[:, j] = _ndtri(((left + right) * 0.5 + 0.5) / n)
    return Zq, Tq


def cluster(Ztr, Zte, seed):
    Zq, Tq = _qtransform(Ztr, Zte)
    return vote_links(Zq, Tq, seed, maps=30, size=8, passes=100)
```

```
It failed after 0.0 s:
refused: the file carries a table of numbers or a long text. A method must work out everything from Ztr.
Score calls left: 2.
```

## run_python Verify erf-grid inverse normal replaces coefficient table; same accuracy?

```python
import numpy as np
from math import erf, sqrt
from movement_lab import vote_links, score, load, standardize

def _grid(npts=4001, lim=6.0):
    x = np.linspace(-lim, lim, npts)
    p = np.array([0.5 * (1.0 + erf(t / sqrt(2.0))) for t in x])
    return p, x

_P, _X = _grid()

def _ndtri(p):
    return np.interp(np.clip(p, 1e-6, 1 - 1e-6), _P, _X)

def _qtransform(Ztr, Zte):
    n, d = Ztr.shape
    Zq = np.empty_like(Ztr); Tq = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]; s = np.sort(col)
        order = np.argsort(col, kind='stable')
        ranks = np.empty(n); ranks[order] = np.arange(1, n + 1)
        Zq[:, j] = _ndtri((ranks - 0.5) / n)
        x = Zte[:, j]
        left = np.searchsorted(s, x, side='left'); right = np.searchsorted(s, x, side='right')
        Tq[:, j] = _ndtri(((left + right) * 0.5 + 0.5) / n)
    return Zq, Tq

def cluster(Ztr, Zte, seed):
    Zq, Tq = _qtransform(Ztr, Zte)
    return vote_links(Zq, Tq, seed, maps=30, size=8, passes=100)

X, y, ch = load('autocorr')
Z, Zt = standardize(X, X)
print(_ndtri(np.array([0.5, 0.00116, 0.999])))
print(score(cluster, sets=('autocorr',), seeds=(1,2,3)))
```

```
script: scripts/step05.py
exit code: 0   time: 28.0 s
--- stdout ---
[ 0.         -3.04588337  3.0902333 ]
{'autocorr': 0.9020061728395061, 'mean': 0.9020061728395061}

```

## score quantile transform via erf lookup table (no literal coefficient table) + 30-map vote_links ensemble

```python
import numpy as np
from math import erf, sqrt
from movement_lab import vote_links


def _ndtri_table(npts=8001, lim=6.0):
    """Inverse normal CDF as a lookup table computed at import time from math.erf."""
    x = np.linspace(-lim, lim, npts)
    p = np.array([0.5 * (1.0 + erf(t / sqrt(2.0))) for t in x])
    return p, x


_P, _X = _ndtri_table()


def _ndtri(p):
    return np.interp(np.clip(p, 1e-6, 1 - 1e-6), _P, _X)


def _qtransform(Ztr, Zte):
    """Empirical CDF of each training column mapped through the inverse normal CDF;
    test rows use the same training CDF (midpoint searchsorted)."""
    n, d = Ztr.shape
    Zq = np.empty_like(Ztr)
    Tq = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]
        s = np.sort(col)
        order = np.argsort(col, kind='stable')
        ranks = np.empty(n)
        ranks[order] = np.arange(1, n + 1)
        Zq[:, j] = _ndtri((ranks - 0.5) / n)
        x = Zte[:, j]
        left = np.searchsorted(s, x, side='left')
        right = np.searchsorted(s, x, side='right')
        Tq[:, j] = _ndtri(((left + right) * 0.5 + 0.5) / n)
    return Zq, Tq


def cluster(Ztr, Zte, seed):
    Zq, Tq = _qtransform(Ztr, Zte)
    return vote_links(Zq, Tq, seed, maps=30, size=8, passes=100)
```

```
mean 0.9016, best so far 0.8944 on the same seeds: +0.0072 (standard error 0.0025; children better / worse: 27 / 11)
  rqa       0.6597  (+0.0220)
  autocorr  0.9005  (-0.0058)
  spectr    0.9896  (+0.0081)
  mix       0.9884  (+0.0104)
  tsfresh   0.9699  (+0.0012)
time 26.8 s. Score calls left: 1.
```

## finish 

```
Done.
```

## Summary

Built: the ±3 clip was replaced by an empirical-quantile transform inside the 30-map ensemble. Each training column's empirical CDF (rank-based) is pushed through the inverse normal CDF for Ztr, and test rows are placed with the same training CDF via midpoint searchsorted; then vote_links(maps=30, size=8, passes=100) runs unchanged on the transformed arrays, with no extra nearest-neighbour correction. The inverse normal is a lookup table computed at import time from math.erf (my first version embedded Acklam's coefficients and was refused as a "table of numbers").

Score: mean 0.9016 vs current best 0.8944 on the same seeds (+0.0072, SE 0.0025; 27 children better, 11 worse). Per set: rqa 0.6597 (+0.0220), autocorr 0.9005 (-0.0058), spectr 0.9896 (+0.0081), mix 0.9884 (+0.0104), tsfresh 0.9699 (+0.0012). Local check on autocorr (5 seeds) showed the transform slightly worse there (0.899 vs 0.903), consistent with the -0.006.

Most likely reason: forcing every feature to a standard-normal marginal removes the heavy-tail leverage that lets a few extreme segments dominate map training and the Manhattan distances, so the 30 co-association matrices are cleaner and the spectral reading is sharper; the gain is largest where the raw features are weakest and most heavy-tailed (rqa) and where the sets are mixed. The small autocorr loss suggests the transform also discards genuine magnitude information in features whose tails are informative.
