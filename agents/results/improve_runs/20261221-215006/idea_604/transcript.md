# Sharpen co-association via row-wise softmax

After averaging the 30 co-association matrices into C (432×432), apply a row-wise softmax with temperature τ=0.5: for each row i, compute softmax(C[i,:] / 0.5), which exponentiates and renormalizes. Then proceed with the standard spectral reading (top_vectors, unit_rows, kmeans_7). Everything else stays the same.

Why: The averaged co-association is dense and dominated by self-links. A softmax with temperature < 1 sharpens the distribution so each row concentrates weight on its strongest co-association partners, making the spectral embedding see cleaner cluster structure.

## read_file movement_lab.py

```
"""movement_lab: the real problem behind this project, small enough for agents.

81 children did 7 movement tasks with a motion sensor on the back (crawling twice): 648
segments. Patrikei et al. (2026), Acta Gymnica 56, e2026.004, described every segment by
27 features, in five versions (feature sets), trained a 5x5 self-organizing map on them
WITHOUT the task labels and cut the map into 7 groups. The better the groups match the
tasks for children the map has never seen, the better the method.

A method is a function that never sees a label:

    cluster(Ztr, Zte, seed) -> (group of each training row, group of each test row)

with at most 7 different groups (whole numbers from 0). score() names each group after its
most frequent task among the TRAINING children and counts the hits on the test children.

Only 54 children are in data/movement_dev.npz. The other 27 are kept apart for a final
test. train_map() draws its random numbers like R, so a seed gives the same map as the R
code of github.com/andrii-patrikei/movement_classification_v2026.

    from movement_lab import score, robust_map
    print(score(robust_map, seeds=range(3)))
"""
import multiprocessing
import os

import numpy as np

import som_core

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = ("rqa", "autocorr", "spectr", "mix", "tsfresh")
TASKS = {1: "shuttle run", 2: "crawling", 3: "cone shuffle run", 4: "ring collection run",
         5: "position change drill", 6: "hoops passing", 7: "bench jumping"}
GROUPS = 7


# data ---------------------------------------------------------------------------------

... [9929 characters cut] ...
e).argmin(1)]


METHODS = {f.__name__: f for f in (classical_map, robust_map, robust_links, vote_links, kmeans_7, spectral_7)}


# scoring ------------------------------------------------------------------------------
def name_groups(groups, y):
    """The most frequent task of every group (ties: the lower number)."""
    T = np.zeros((int(max(groups)) + 1, 8), int)
    np.add.at(T, (groups, y), 1)
    return T[:, 1:].argmax(1) + 1


def hits(gtr, gte, ytr, yte):
    """True for every test row whose group carries its task's name."""
    gtr, gte = np.asarray(gtr).astype(int), np.asarray(gte).astype(int)
    if len(gtr) != len(ytr) or len(gte) != len(yte):
        raise ValueError("cluster() must return one group for every row")
    if len(set(gtr) | set(gte)) > GROUPS or min(gtr.min(), gte.min()) < 0:
        raise ValueError(f"at most {GROUPS} groups, numbered from 0")
    name = np.append(name_groups(gtr, ytr), np.zeros(GROUPS, int))     # a group without training rows is wrong
    return name[np.minimum(gte, len(name) - 1)] == yte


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


_work = None


def _run_part(part):
    return _work(part)

```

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

## run_python Probe S matrix stats and compare softmax variant vs base on autocorr, seed 1

```python
import math, time
import numpy as np
from movement_lab import load, standardize, train_map, dist, links, top_vectors, unit_rows, kmeans, score

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.0,8.0
        for _ in range(50):
            mid=0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2))<p: lo=mid
            else: hi=mid
        tab[r]=0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N,d = Ztr.shape; tab=_quantile_table(N)
    Qtr=np.empty_like(Ztr,dtype=float); Qte=np.empty_like(Zte,dtype=float)
    for j in range(d):
        col=Ztr[:,j]; order=np.argsort(col,kind="stable"); ranks=np.empty(N,dtype=np.int64); ranks[order]=np.arange(N)
        Qtr[:,j]=tab[ranks]
        pos=np.clip(np.searchsorted(col[order],Zte[:,j]),0,N-1); Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip), np.clip(Qte,-clip,clip)

def _S_T(Ztr, Zte, seed, maps=30, size=8, passes=100):
    n,m = len(Ztr), len(Zte)
    S=np.zeros((n,n)); T=np.zeros((m,n))
    for i in range(maps):
        W=train_map(Ztr, 1000*seed+i, size, passes=passes)
        a,b = dist(Ztr,W).argmin(1), dist(Zte,W).argmin(1)
        C = links(Ztr,W) + np.diag(2.0*np.bincount(a,minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps; T += Q[np.ix_(b,a)]/maps
    return S, T

def softmax_rows(A, tau):
    B = A/tau
    B = B - B.max(1, keepdims=True)
    E = np.exp(B); return E/E.sum(1, keepdims=True)

def cluster_base(Ztr, Zte, seed):
    Ztr,Zte = _qnorm(Ztr,Zte,2.5)
    S,T = _S_T(Ztr,Zte,seed)
    w,U,d = top_vectors(S,7)
    lab,centres = kmeans(unit_rows(U),7,seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

def cluster_soft(Ztr, Zte, seed, tau=0.5):
    Ztr,Zte = _qnorm(Ztr,Zte,2.5)
    S,T = _S_T(Ztr,Zte,seed)
    print("S stats: rowsum min/max", S.sum(1).min(), S.sum(1).max(), "diag mean", np.diag(S).mean(), "offdiag max", S.max())
    Ss = softmax_rows(S,tau); Ts = softmax_rows(T,tau)
    print("Ss stats: offdiag max", Ss.max(), "top1 weight mean", Ss.max(1).mean())
    w,U,d = top_vectors(Ss,7)
    lab,centres = kmeans(unit_rows(U),7,seed)
    V = unit_rows(Ts@U/w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

X,y,ch = load("autocorr")
names=list(dict.fromkeys(ch)); folds={}
from movement_lab import folds as F
fl = F(ch, 1, k=9)
te = fl[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr,Zte = standardize(X[tr],X[te])
t0=time.time()
gtr,gte = cluster_soft(Ztr,Zte,1)
print("time", time.time()-t0, "n groups", len(set(gtr)|set(gte)))
print("acc base", score(cluster_base, sets=("autocorr",), seeds=(1,)))
print("acc soft", score(cluster_soft, sets=("autocorr",), seeds=(1,)))
```

```
script: scripts/step01.py
exit code: 0   time: 21.49 s
--- stdout ---
S stats: rowsum min/max 3.087588381440615 11.009726697981264 diag mean 0.5171849317862933 offdiag max 0.6305670530095083
Ss stats: offdiag max 0.008673542483902511 top1 weight mean 0.007009092589372913
time 1.9732754230499268 n groups 7
acc base {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}
S stats: rowsum min/max 3.2222382349233243 12.116168955555676 diag mean 0.5185990792716694 offdiag max 0.6323059187856263
Ss stats: offdiag max 0.008646922105009735 top1 weight mean 0.007013754332736503
S stats: rowsum min/max 3.3839849524660615 10.87020565870888 diag mean 0.5159568555119024 offdiag max 0.6301882022476887
Ss stats: offdiag max 0.008629973247846602 top1 weight mean 0.00698883614557613
S stats: rowsum min/max 3.371723527229728 11.09355162730542 diag mean 0.5166693942602714 offdiag max 0.6362381579772883
Ss stats: offdiag max 0.00877488812860732 top1 weight mean 0.006995659276765236
S stats: rowsum min/max 3.9274549881235252 10.48909070861751 diag mean 0.5179116547814412 offdiag max 0.638432514345558
Ss stats: offdiag max 0.008805923346355247 top1 weight mean 0.007017941011981167
S stats: rowsum min/max 3.087588381440615 11.009726697981264 diag mean 0.5171849317862933 offdiag max 0.6305670530095083
Ss stats: offdiag max 0.008673542483902511 top1 weight mean 0.007009092589372913
S stats: rowsum min/max 3.7106617837413842 10.979998930582585 diag mean 0.5179134653548989 offdiag max 0.6268026830073675
Ss stats: offdiag max 0.00859351891143596 top1 weight mean 0.007018292706601599
S stats: rowsum min/max 3.334342724519482 10.819970254249842 diag mean 0.5169220569423465 offdiag max 0.6335306223658627
Ss stats: offdiag max 0.008729607599970731 top1 weight mean 0.006999252347846712
S stats: rowsum min/max 3.2921811456322287 11.01013591385353 diag mean 0.5187056429558181 offdiag max 0.636154917598517
Ss stats: offdiag max 0.008797843756173731 top1 weight mean 0.0070213941321666
S stats: rowsum min/max 3.461838130390815 10.627944252361225 diag mean 0.5159232905155202 offdiag max 0.6298029327427631
Ss stats: offdiag max 0.008682952992128767 top1 weight mean 0.00698784418573446
acc soft {'autocorr': 0.8356481481481481, 'mean': 0.8356481481481481}

```

## finish 

```
Done.
```

## Summary

Built the proposed idea: vote_links (30 maps, size 8) on quantile-normalized features, with row-wise softmax (τ=0.5) applied to the averaged 432×432 co-association S and to T before the spectral reading (top_vectors/unit_rows/kmeans_7). Probe on autocorr, seed 1: 0.836 vs 0.900 for the current best — a ~0.065 loss, far beyond seed noise. Reason (measured): S entries are small (max ~0.63, row sums 3–11), so dividing by τ=0.5 yields logits ≤1.3 and the softmax is nearly uniform (top weight ~0.0087); it flattens the co-association structure instead of sharpening it, so the spectral embedding loses cluster information. The idea fails because τ=0.5 is far too large for this matrix's scale; no rescue attempted.
