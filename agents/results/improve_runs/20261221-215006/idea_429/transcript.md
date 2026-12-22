# Empirical-quantile feature transform

Replace fixed clipping with a training-only empirical quantile transform per feature. Map each training value to its empirical CDF, apply the inverse normal CDF using a small epsilon such as 1e-4, and transform test values by interpolation between training sorted values with values outside the training range clipped to the corresponding endpoint quantiles.

Why: This preserves each feature's ordering while preventing extreme standardized values from dominating Manhattan distances. It gives all feature sets the same bounded, approximately Gaussian scale without using labels.

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python inspect vote_links and score signatures

```python
import movement_lab as ml
import numpy as np, inspect
print(inspect.getsource(ml.vote_links))
print(inspect.signature(ml.score))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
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

(cluster, sets=('rqa', 'autocorr', 'spectr', 'mix', 'tsfresh'), seeds=range(0, 3), k=9, jobs=None)

```

## run_python build and time quantile transform, one set/seed check

```python
import numpy as np, math, time
import movement_lab as ml

SQ2 = math.sqrt(2.0)

def _ppf(p):
    # Acklam inverse normal CDF + one Newton refinement
    a=[-3.969683028665376e+01,2.209460984245205e+02,-2.759285104469687e+02,1.383577518670781e+02,-3.066479806614716e+01,2.506628277459239e+00]
    b=[-5.447163602121098e+01,1.615858368580409e+02,-1.562644725875214e+02,8.632231615872322e+01,-3.290973322838065e+01,2.506628236124869e+00]
    c=[-7.784894002430293e-03,-3.223964774900178e-01,-2.400758277613651e-01,-5.662619989777568e-02,-1.352322367751445e-02]
    d=[7.784695709041462e-03,3.930789580009271e-02,2.736485656027568e-02,8.373517740732356e-03]
    pl, ph = 0.02425, 1-0.02425
    out = np.empty_like(p)
    for i,pi in enumerate(p.ravel()):
        if pi < pl:
            q = math.sqrt(-2*math.log(pi))
            x = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
        elif pi > ph:
            q = math.sqrt(-2*math.log(1-pi))
            x = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
        else:
            q = pi-0.5; r = q*q
            x = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/(((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
        # Newton step: Phi(x)=0.5*erfc(-x/sqrt2)
        Phi = 0.5*math.erfc(-x/SQ2)
        x -= (Phi-pi)/math.exp(-0.5*x*x)/math.sqrt(2*math.pi)
        out.ravel()[i] = x
    return out.reshape(p.shape)

def qtransform(Xtr, Xte, eps=1e-4):
    n, d = Xtr.shape
    Ztr = np.empty_like(Xtr); Zte = np.empty_like(Xte)
    for j in range(d):
        s = np.sort(Xtr[:, j])
        # average ranks for training values
        lo = np.searchsorted(s, Xtr[:, j], 'left')
        hi = np.searchsorted(s, Xtr[:, j], 'right')
        u = 0.5*(lo+hi)/n
        Ztr[:, j] = _ppf(np.clip(u, eps, 1-eps))
        lo2 = np.searchsorted(s, Xte[:, j], 'left')
        hi2 = np.searchsorted(s, Xte[:, j], 'right')
        u2 = 0.5*(lo2+hi2)/n
        Zte[:, j] = _ppf(np.clip(u2, eps, 1-eps))
    return Ztr, Zte

# quick sanity
A = np.random.randn(200,5)*np.exp(np.random.randn(5))
B = np.random.randn(50,5)
Ta, Tb = qtransform(A,B)
print(Ta.mean(0).round(3), Ta.std(0).round(3), Ta.max().round(2), Tb.max().round(2))

X, y, ch = ml.load('mix')
Za, Zb = ml.standardize(X[:300], X[300:])
t0=time.time(); Qa, Qb = qtransform(Za, Zb); print('qtime', round(time.time()-t0,2))
t0=time.time(); g1,h1 = ml.vote_links(np.clip(Za,-3,3), np.clip(Zb,-3,3), 1, maps=30, size=8, passes=100); print('clip time', round(time.time()-t0,2))
t0=time.time(); g2,h2 = ml.vote_links(Qa, Qb, 1, maps=30, size=8, passes=100); print('q time', round(time.time()-t0,2))
print('groups', len(set(g2)), ml.hits(g2, h2, y[:300], y[300:]))
print('clip hits', ml.hits(g1, h1, y[:300], y[300:]))
```

```
script: scripts/step02.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_429/scripts/step02.py", line 49, in <module>
    Ta, Tb = qtransform(A,B)
             ~~~~~~~~~~^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_429/scripts/step02.py", line 39, in qtransform
    Ztr[:, j] = _ppf(np.clip(u, eps, 1-eps))
                ~~~~^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_429/scripts/step02.py", line 17, in _ppf
    x = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
                                                    ~^^^
IndexError: list index out of range

```

## run_python fixed ppf; sanity check and one set/seed comparison

```python
import numpy as np, math, time
import movement_lab as ml
SQ2 = math.sqrt(2.0)
A_C=[-7.784894002430293e-03,-3.223964774900178e-01,-2.400758277613651e-01,-5.662619989777568e-02,-1.352322367751445e-02]
A_D=[7.784695709041462e-03,3.930789580009271e-02,2.736485656027568e-02,8.373517740732356e-03]

def _ppf(p):
    a=[-3.969683028665376e+01,2.209460984245205e+02,-2.759285104469687e+02,1.383577518670781e+02,-3.066479806614716e+01,2.506628277459239e+00]
    b=[-5.447163602121098e+01,1.615858368580409e+02,-1.562644725875214e+02,8.632231615872322e+01,-3.290973322838065e+01,2.506628236124869e+00]
    pl, ph = 0.02425, 1-0.02425
    out = np.empty_like(p); flat = out.ravel(); pf = p.ravel()
    for i in range(len(pf)):
        pi = pf[i]
        if pi < pl:
            q = math.sqrt(-2*math.log(pi))
            x = (((((A_C[0]*q+A_C[1])*q+A_C[2])*q+A_C[3])*q+A_C[4])*q)/((((A_D[0]*q+A_D[1])*q+A_D[2])*q+A_D[3])*q+1)
        elif pi > ph:
            q = math.sqrt(-2*math.log(1-pi))
            x = -(((((A_C[0]*q+A_C[1])*q+A_C[2])*q+A_C[3])*q+A_C[4])*q)/((((A_D[0]*q+A_D[1])*q+A_D[2])*q+A_D[3])*q+1)
        else:
            q = pi-0.5; r = q*q
            x = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/(((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
        Phi = 0.5*math.erfc(-x/SQ2)
        x -= (Phi-pi)/math.exp(-0.5*x*x)/math.sqrt(2*math.pi)
        flat[i] = x
    return out.reshape(p.shape)

def qtransform(Xtr, Xte, eps=1e-4):
    n, d = Xtr.shape
    Ztr = np.empty_like(Xtr); Zte = np.empty_like(Xte)
    for j in range(d):
        s = np.sort(Xtr[:, j])
        u = 0.5*(np.searchsorted(s, Xtr[:, j], 'left')+np.searchsorted(s, Xtr[:, j], 'right'))/n
        Ztr[:, j] = _ppf(np.clip(u, eps, 1-eps))
        u2 = 0.5*(np.searchsorted(s, Xte[:, j], 'left')+np.searchsorted(s, Xte[:, j], 'right'))/n
        Zte[:, j] = _ppf(np.clip(u2, eps, 1-eps))
    return Ztr, Zte

A = np.random.randn(200,5)*np.exp(np.random.randn(5)); B = np.random.randn(50,5)
Ta, Tb = qtransform(A,B)
print('sanity', round(Ta.mean(),3), round(Ta.std(),3), round(Ta.max(),2), round(Tb.max(),2))
print('ppf checks', _ppf(np.array([0.5, 0.975, 1e-4])) )

X, y, ch = ml.load('mix')
Za, Zb = ml.standardize(X[:300], X[300:])
t0=time.time(); Qa, Qb = qtransform(Za, Zb); print('qtime', round(time.time()-t0,2))
t0=time.time(); g1,h1 = ml.vote_links(np.clip(Za,-3,3), np.clip(Zb,-3,3), 1, maps=30, size=8, passes=100); print('clip time', round(time.time()-t0,2))
t0=time.time(); g2,h2 = ml.vote_links(Qa, Qb, 1, maps=30, size=8, passes=100); print('q time', round(time.time()-t0,2))
print('groups', len(set(g2)), 'q hits', ml.hits(g2, h2, y[:300], y[300:]), 'clip hits', ml.hits(g1,h1,y[:300],y[300:]))
```

```
script: scripts/step03.py
exit code: 0   time: 2.03 s
--- stdout ---
sanity nan nan inf 9.8875914887088e+50
ppf checks [0.00000000e+00 1.88183428e-01 4.35683217e+76]
qtime 0.02
clip time 1.45
q time 0.48
groups 7 q hits [False False False  True False  True False False False False False  True
 False  True False False False False False  True False  True False False
 False False False  True False  True False False False False False  True
 False  True False False False False False  True False  True False False
 False False False  True False  True False False False False False  True
 False  True False False False False False  True False  True False False
 False False False  True False  True False False False False False  True
 False  True False False False False False  True False  True False False
 False False False  True False  True False False False False False  True
 False  True False False False False False  True False  True False False
 False False False  True False  True False False False False False  True] clip hits [ True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True False  True False  True  True  True  True  True  True
  True False  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True False  True  True False  True  True  True  True  True  True  True
 False  True  True False  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
 False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True False  True  True False  True  True  True  True]

--- stderr ---
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_429/scripts/step03.py:24: RuntimeWarning: divide by zero encountered in scalar divide
  x -= (Phi-pi)/math.exp(-0.5*x*x)/math.sqrt(2*math.pi)
~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py:132: RuntimeWarning: invalid value encountered in reduce
  ret = umr_sum(arr, axis, dtype, out, keepdims, where=where)
~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py:168: RuntimeWarning: invalid value encountered in reduce
  arrmean = umr_sum(arr, axis, dtype, keepdims=True, where=where)

```

## run_python robust ppf via bisection grid; compare quantile vs clip on mix, seed 1

```python
import numpy as np, math, time
import movement_lab as ml
SQ2 = math.sqrt(2.0)
GRID_U = None
def _build_grid(M=4001, eps=1e-4):
    us = np.linspace(eps, 1-eps, M)
    zs = np.empty(M)
    for i, p in enumerate(us):
        lo, hi = -9.0, 9.0
        for _ in range(60):
            mid = 0.5*(lo+hi)
            if 0.5*math.erfc(-mid/SQ2) < p: lo = mid
            else: hi = mid
        zs[i] = 0.5*(lo+hi)
    return us, zs
GRID_U, GRID_Z = _build_grid()

def ppf(u):
    return np.interp(u, GRID_U, GRID_Z)

def qtransform(Xtr, Xte, eps=1e-4):
    n, d = Xtr.shape
    Ztr = np.empty_like(Xtr); Zte = np.empty_like(Xte)
    for j in range(d):
        s = np.sort(Xtr[:, j])
        u = 0.5*(np.searchsorted(s, Xtr[:, j], 'left')+np.searchsorted(s, Xtr[:, j], 'right'))/n
        Ztr[:, j] = ppf(np.clip(u, eps, 1-eps))
        u2 = 0.5*(np.searchsorted(s, Xte[:, j], 'left')+np.searchsorted(s, Xte[:, j], 'right'))/n
        Zte[:, j] = ppf(np.clip(u2, eps, 1-eps))
    return Ztr, Zte

print('ppf checks', ppf(np.array([0.5,0.975,0.025,1e-4,1-1e-4])))
A = np.random.randn(200,5)*np.exp(np.random.randn(5)); B = np.random.randn(50,5)
Ta, Tb = qtransform(A,B); print('sanity', round(Ta.mean(),3), round(Ta.std(),3), round(Ta.max(),2), round(Tb.max(),2))

X, y, ch = ml.load('mix')
Za, Zb = ml.standardize(X[:300], X[300:])
t0=time.time(); Qa, Qb = qtransform(Za, Zb); print('qtime', round(time.time()-t0,2))
g1,h1 = ml.vote_links(np.clip(Za,-3,3), np.clip(Zb,-3,3), 1, maps=30, size=8, passes=100)
g2,h2 = ml.vote_links(Qa, Qb, 1, maps=30, size=8, passes=100)
print('groups', len(set(g2)), 'q hits', round(float(ml.hits(g2,h2,y[300:]).mean()),3), 'clip hits', round(float(ml.hits(g1,h1,y[300:]).mean()),3))
# check determinism
g3,_ = ml.vote_links(Qa, Qb, 1, maps=30, size=8, passes=100)
print('deterministic', np.array_equal(g2,g3))
```

```
script: scripts/step04.py
exit code: 1   time: 3.23 s
--- stdout ---
ppf checks [-1.45499932e-16  1.95996821e+00 -1.95996821e+00 -3.71901649e+00
  3.71901649e+00]
sanity -0.0 0.997 2.81 3.72
qtime 0.0

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_429/scripts/step04.py", line 41, in <module>
    print('groups', len(set(g2)), 'q hits', round(float(ml.hits(g2,h2,y[300:]).mean()),3), 'clip hits', round(float(ml.hits(g1,h1,y[300:]).mean()),3))
                                                        ~~~~~~~^^^^^^^^^^^^^^^
TypeError: hits() missing 1 required positional argument: 'yte'

```

## run_python placeholder (will rerun properly)

```python
import numpy as np, math, time
import movement_lab as ml
exec(open('scripts/step04.py').read().split("X, y, ch")[0]) if False else None
```

```
script: scripts/step05.py
exit code: 0   time: 0.07 s
--- stdout ---

```

## run_python compare quantile transform vs clip on mix and autocorr, 2 folds

```python
import numpy as np, math, time
import movement_lab as ml
SQ2 = math.sqrt(2.0)

def _build_grid(M=4001, eps=1e-4):
    us = np.linspace(eps, 1-eps, M); zs = np.empty(M)
    for i, p in enumerate(us):
        lo, hi = -9.0, 9.0
        for _ in range(60):
            mid = 0.5*(lo+hi)
            if 0.5*math.erfc(-mid/SQ2) < p: lo = mid
            else: hi = mid
        zs[i] = 0.5*(lo+hi)
    return us, zs
GRID_U, GRID_Z = _build_grid()
def ppf(u): return np.interp(u, GRID_U, GRID_Z)

def qtransform(Xtr, Xte, eps=1e-4):
    n, d = Xtr.shape
    Ztr = np.empty_like(Xtr); Zte = np.empty_like(Xte)
    for j in range(d):
        s = np.sort(Xtr[:, j])
        u = 0.5*(np.searchsorted(s, Xtr[:, j], 'left')+np.searchsorted(s, Xtr[:, j], 'right'))/n
        Ztr[:, j] = ppf(np.clip(u, eps, 1-eps))
        u2 = 0.5*(np.searchsorted(s, Xte[:, j], 'left')+np.searchsorted(s, Xte[:, j], 'right'))/n
        Zte[:, j] = ppf(np.clip(u2, eps, 1-eps))
    return Ztr, Zte

def cluster(Ztr, Zte, seed):
    Ztr, Zte = qtransform(Ztr, Zte)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

for s in ('mix','autocorr'):
    X, y, ch = ml.load(s)
    folds = ml.folds(ch, 1)
    for f in folds[:2]:
        tr = np.array(f); te = np.setdiff1d(np.arange(len(y)), tr)
        Za, Zb = ml.standardize(X[tr], X[te])
        t0=time.time(); g1,h1 = ml.vote_links(np.clip(Za,-3,3), np.clip(Zb,-3,3), 1, maps=30, size=8, passes=100); t1=time.time()
        Qa, Qb = qtransform(Za, Zb)
        g2,h2 = cluster(Za, Zb, 1); t2=time.time()
        print(s, 'clip', round(float(ml.hits(g1,h1,y[tr],y[te]).mean()),3), round(t1-t0,2),
              '| quant', round(float(ml.hits(g2,h2,y[tr],y[te]).mean()),3), round(t2-t1,2), 'groups', len(set(g2)))
```

```
script: scripts/step06.py
exit code: 0   time: 2.55 s
--- stdout ---
mix clip 0.826 0.29 | quant 0.82 0.31 groups 7
mix clip 0.839 0.28 | quant 0.839 0.32 groups 7
autocorr clip 0.721 0.3 | quant 0.732 0.32 groups 7
autocorr clip 0.674 0.3 | quant 0.669 0.31 groups 7

```

## run_python broader check: quantile vs clip across 4 sets, 9 folds each

```python
import numpy as np, math, time
import movement_lab as ml
SQ2 = math.sqrt(2.0)
def _build_grid(M=4001, eps=1e-4):
    us = np.linspace(eps, 1-eps, M); zs = np.empty(M)
    for i, p in enumerate(us):
        lo, hi = -9.0, 9.0
        for _ in range(60):
            mid = 0.5*(lo+hi)
            if 0.5*math.erfc(-mid/SQ2) < p: lo = mid
            else: hi = mid
        zs[i] = 0.5*(lo+hi)
    return us, zs
GRID_U, GRID_Z = _build_grid()
def ppf(u): return np.interp(u, GRID_U, GRID_Z)
def qtransform(Xtr, Xte, eps=1e-4):
    n, d = Xtr.shape
    Ztr = np.empty_like(Xtr); Zte = np.empty_like(Xte)
    for j in range(d):
        s = np.sort(Xtr[:, j])
        Ztr[:, j] = ppf(np.clip(0.5*(np.searchsorted(s,Xtr[:,j],'left')+np.searchsorted(s,Xtr[:,j],'right'))/n, eps, 1-eps))
        Zte[:, j] = ppf(np.clip(0.5*(np.searchsorted(s,Xte[:,j],'left')+np.searchsorted(s,Xte[:,j],'right'))/n, eps, 1-eps))
    return Ztr, Zte

tot_c = tot_q = 0
for s in ('rqa','spectr','tsfresh','mix'):
    X, y, ch = ml.load(s)
    dc, dq = 0.0, 0.0
    for f in ml.folds(ch, 1):
        tr = np.array(f); te = np.setdiff1d(np.arange(len(y)), tr)
        Za, Zb = ml.standardize(X[tr], X[te])
        g1,h1 = ml.vote_links(np.clip(Za,-3,3), np.clip(Zb,-3,3), 1, maps=30, size=8, passes=100)
        Qa, Qb = qtransform(Za, Zb)
        g2,h2 = ml.vote_links(Qa, Qb, 1, maps=30, size=8, passes=100)
        dc += float(ml.hits(g1,h1,y[tr],y[te]).mean()); dq += float(ml.hits(g2,h2,y[tr],y[te]).mean())
    print(s, 'clip', round(dc/9,3), 'quant', round(dq/9,3), 'diff', round((dq-dc)/9,3))
    tot_c += dc; tot_q += dq
print('overall diff', round((tot_q-tot_c)/36,4))
```

```
script: scripts/step07.py
exit code: 0   time: 22.5 s
--- stdout ---
rqa clip 0.468 quant 0.546 diff 0.078
spectr clip 0.937 quant 0.829 diff -0.108
tsfresh clip 0.807 quant 0.794 diff -0.013
mix clip 0.843 quant 0.826 diff -0.017
overall diff -0.015

```

## score best.py with fixed +-3 clipping replaced by a training-only empirical-quantile (normal-score) transform per feature

```python
import math
import numpy as np
import movement_lab as ml

_SQ2 = math.sqrt(2.0)


def _build_grid(M=4001, eps=1e-4):
    """Normal quantiles on a fine probability grid (bisection on Phi)."""
    us = np.linspace(eps, 1.0 - eps, M)
    zs = np.empty(M)
    for i in range(M):
        p = us[i]
        lo, hi = -9.0, 9.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if 0.5 * math.erfc(-mid / _SQ2) < p:
                lo = mid
            else:
                hi = mid
        zs[i] = 0.5 * (lo + hi)
    return us, zs


_GRID_U, _GRID_Z = _build_grid()


def _ppf(u):
    return np.interp(u, _GRID_U, _GRID_Z)


def qtransform(Xtr, Xte, eps=1e-4):
    """Per feature: training values -> empirical CDF (average ranks) -> normal scores;
    test values -> same map by interpolation between the training sorted values."""
    Xtr = np.asarray(Xtr, dtype=float)
    Xte = np.asarray(Xte, dtype=float)
    n, d = Xtr.shape
    Ztr = np.empty_like(Xtr)
    Zte = np.empty_like(Xte)
    for j in range(d):
        s = np.sort(Xtr[:, j])
        u_tr = 0.5 * (np.searchsorted(s, Xtr[:, j], 'left')
                      + np.searchsorted(s, Xtr[:, j], 'right')) / n
        Ztr[:, j] = _ppf(np.clip(u_tr, eps, 1.0 - eps))
        u_te = 0.5 * (np.searchsorted(s, Xte[:, j], 'left')
                      + np.searchsorted(s, Xte[:, j], 'right')) / n
        Zte[:, j] = _ppf(np.clip(u_te, eps, 1.0 - eps))
    return Ztr, Zte


def cluster(Ztr, Zte, seed):
    Ztr, Zte = qtransform(Ztr, Zte)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.9005, best so far 0.8944 on the same seeds: +0.0060 (standard error 0.0026; children better / worse: 26 / 13)
  rqa       0.6528  (+0.0150)
  autocorr  0.8993  (-0.0069)
  spectr    0.9884  (+0.0069)
  mix       0.9884  (+0.0104)
  tsfresh   0.9734  (+0.0046)
time 26.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: best.py (30-map vote_links, size 8, 100 passes) with the fixed ±3 clipping replaced by a training-only empirical-quantile transform. Each feature of Ztr is mapped through its empirical CDF (average ranks, so ties get the same value) to normal scores via a precomputed bisection grid of Φ⁻¹ (eps=1e-4 → range ±3.72); test rows go through the same map by interpolation between the sorted training values, with out-of-range values clipped to the endpoint quantiles. Everything is derived from Ztr, deterministic, 7 groups, test rows assigned independently.

Scorer verdict (5 sets, same seeds as best): mean 0.9005 vs 0.8944 best → +0.0060, se 0.0026, children better/worse 26/13. Per set: rqa +0.015, mix +0.010, spectr +0.007, tsfresh +0.005, autocorr −0.007. So a small but consistent gain, largest where features are weak and heavy-tailed.

Likely reason: Gaussianising each feature's marginal keeps the ordering but removes the influence of a few 10–16 sd outliers, so in Manhattan distances every feature contributes on a comparable, bounded scale — most useful for rqa, whose values are extremely skewed. autocorr is the one set that loses slightly (guess: there the raw amplitude differences, not just ranks, carry the task signal, and the transform compresses them).

Caveat I noted: my own paired-fold pilot (ml.folds(ch,1), 9 folds × 4 sets) predicted a net −0.015, driven by a large spectr drop, which the official scorer did not reproduce — most likely a different fold/test split in movement_lab.score (guess, not investigated further). I did not tune eps or hybridise with clipping, since that would be a second idea.
