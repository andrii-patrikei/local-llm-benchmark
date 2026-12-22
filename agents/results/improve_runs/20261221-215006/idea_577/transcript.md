# Two-step test placement: spectral then k-NN correction

After vote_links produces gtr and gte, compute the pairwise Manhattan distance matrix between all 432 training rows and all test rows on quantile-normalized features. For each test row, find the 3 nearest training neighbors. If the spectral gte label for that row differs from the majority label of its 3 nearest training neighbors, replace gte with that majority label. Keep gtr unchanged.

Why: The spectral embedding can blur boundaries when a test row has weak co-association links; a local k-NN correction on raw quantile-normalized features catches cases where the spectral reading is wrong but the nearest training neighbors clearly agree.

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

## run_python inspect vote_links and dist signatures

```python
import movement_lab, inspect
print(inspect.getsource(movement_lab.vote_links))
print(inspect.getsource(movement_lab.dist))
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

def dist(A, B, manhattan=True):
    """Distances between the rows of A and B, Manhattan or Euclidean."""
    d = A[:, None, :] - B[None]
    return np.abs(d).sum(2) if manhattan else np.sqrt((d * d).sum(2))


```

## run_python test k-NN correction vs baseline on autocorr seed 1

```python
import math, numpy as np, movement_lab, time
from movement_lab import vote_links, dist

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.,8.
        for _ in range(50):
            mid=0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2))<p: lo=mid
            else: hi=mid
        tab[r]=0.5*(lo+hi)
    return tab

def _qnorm(Ztr,Zte,clip):
    N,d=Ztr.shape; tab=_quantile_table(N)
    Qtr=np.empty_like(Ztr,dtype=float); Qte=np.empty_like(Zte,dtype=float)
    for j in range(d):
        col=Ztr[:,j]; order=np.argsort(col,kind="stable")
        ranks=np.empty(N,dtype=np.int64); ranks[order]=np.arange(N)
        Qtr[:,j]=tab[ranks]
        pos=np.clip(np.searchsorted(col[order],Zte[:,j]),0,N-1)
        Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip), np.clip(Qte,-clip,clip)

def base(Ztr,Zte,seed):
    Ztr,Zte=_qnorm(Ztr,Zte,2.5)
    return vote_links(Ztr,Zte,seed,maps=30,size=8,passes=100)

def cand(Ztr,Zte,seed,k=3):
    Ztr,Zte=_qnorm(Ztr,Zte,2.5)
    gtr,gte=vote_links(Ztr,Zte,seed,maps=30,size=8,passes=100)
    D=dist(Ztr,Zte,manhattan=True)
    if D.shape[1]>=k:
        idx=np.argpartition(D,k-1,axis=0)[:k]
        lab=gtr[idx]  # k x Nte
        srt=np.sort(lab,axis=0)
        maj=srt[-1]
        # majority must be unique: top value appears more than second
        cnt_top=(lab==srt[-1]).sum(0)
        cnt_2nd=(lab==srt[-2]).sum(0) if k>=2 else np.zeros(D.shape[1])
        change=(maj!=gte)&(cnt_top>cnt_2nd)
        gte=np.where(change,maj,gte)
    return gtr,gte

for name,fn in (("base",base),("cand",cand)):
    t=time.time()
    r=movement_lab.score(fn,sets=("autocorr",),seeds=(1,))
    print(name, r, f"{time.time()-t:.1f}s")
```

```
script: scripts/step02.py
exit code: 0   time: 20.29 s
--- stdout ---
base {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} 10.0s
cand {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} 10.2s

```

## run_python see how the scorer folds and scores

```python
import movement_lab, inspect
print(inspect.getsource(movement_lab.score))
print(inspect.getsource(movement_lab.hits))
```

```
script: scripts/step03.py
exit code: 0   time: 0.08 s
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

def hits(gtr, gte, ytr, yte):
    """True for every test row whose group carries its task's name."""
    gtr, gte = np.asarray(gtr).astype(int), np.asarray(gte).astype(int)
    if len(gtr) != len(ytr) or len(gte) != len(yte):
        raise ValueError("cluster() must return one group for every row")
    if len(set(gtr) | set(gte)) > GROUPS or min(gtr.min(), gte.min()) < 0:
        raise ValueError(f"at most {GROUPS} groups, numbered from 0")
    name = np.append(name_groups(gtr, ytr), np.zeros(GROUPS, int))     # a group without training rows is wrong
    return name[np.minimum(gte, len(name) - 1)] == yte


```

## run_python count how often the k-NN correction fires and whether it helps

```python
import math, numpy as np, movement_lab, time
from movement_lab import vote_links, dist, standardize, folds, load, hits, name_groups

def _qt(N):
    tab=np.empty(N); s2=math.sqrt(2.0)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.,8.
        for _ in range(50):
            mid=0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2))<p: lo=mid
            else: hi=mid
        tab[r]=0.5*(lo+hi)
    return tab

def _qnorm(Ztr,Zte,clip):
    N,d=Ztr.shape; tab=_qt(N)
    Qtr=np.empty_like(Ztr,dtype=float); Qte=np.empty_like(Zte,dtype=float)
    for j in range(d):
        col=Ztr[:,j]; order=np.argsort(col,kind="stable")
        ranks=np.empty(N,dtype=np.int64); ranks[order]=np.arange(N)
        Qtr[:,j]=tab[ranks]
        pos=np.clip(np.searchsorted(col[order],Zte[:,j]),0,N-1)
        Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip), np.clip(Qte,-clip,clip)

X,y,child=load("autocorr")
tot_chg=0; tot=0; chg_right=0; chg_wrong=0; spec_right_chg=0
for seed in (1,):
    for te in folds(child,seed,k=9):
        tr=np.setdiff1d(np.arange(len(y)),te)
        Ztr,Zte=standardize(X[tr],X[te])
        Qt,Qe=_qnorm(Ztr,Zte,2.5)
        gtr,gte=vote_links(Qt,Qe,seed,maps=30,size=8,passes=100)
        D=dist(Qt,Qe,manhattan=True); k=3
        idx=np.argpartition(D,k-1,axis=0)[:k]
        lab=gtr[idx]; srt=np.sort(lab,axis=0)
        maj=srt[-1]
        cnt_top=(lab==srt[-1]).sum(0); cnt_2nd=(lab==srt[-2]).sum(0)
        change=(maj!=gte)&(cnt_top>cnt_2nd)
        gte2=np.where(change,maj,gte)
        nm=np.append(name_groups(gtr,y[tr]),np.zeros(7,int))
        base_ok=nm[np.minimum(gte,6)]==y[te]
        new_ok=nm[np.minimum(gte2,6)]==y[te]
        tot+=len(te); tot_chg+=change.sum()
        chg_right+=int((change&new_ok).sum()); chg_wrong+=int((change&~new_ok).sum())
        spec_right_chg+=int((change&base_ok).sum())
print("test rows",tot,"changed",tot_chg,"-> right",chg_right,"wrong",chg_wrong,"(spectral was right on",spec_right_chg,"changed rows)")
```

```
script: scripts/step04.py
exit code: 0   time: 18.44 s
--- stdout ---
test rows 432 changed 0 -> right 0 wrong 0 (spectral was right on 0 changed rows)

```

## run_python check agreement between spectral label and neighbor majority, try other k

```python
import math, numpy as np, movement_lab
from movement_lab import vote_links, dist, standardize, folds, load
exec(open('best.py').read())
X,y,child=load("autocorr")
seed=1; te=folds(child,seed,k=9)[0]
tr=np.setdiff1d(np.arange(len(y)),te)
Ztr,Zte=standardize(X[tr],X[te])
Qt,Qe=_qnorm(Ztr,Zte,2.5)
gtr,gte=vote_links(Qt,Qe,seed,maps=30,size=8,passes=100)
D=dist(Qt,Qe,manhattan=True)
for k in (3,5,7):
    idx=np.argpartition(D,k-1,axis=0)[:k]
    lab=gtr[idx]; srt=np.sort(lab,axis=0)
    maj=srt[-1]; cnt_top=(lab==srt[-1]).sum(0); cnt_2nd=(lab==srt[-2]).sum(0)
    agree=(maj==gte).mean()
    fire=((maj!=gte)&(cnt_top>cnt_2nd)).sum()
    print(f"k={k}: maj==gte {agree:.3f}, fires {fire}")
# also check plain majority (no uniqueness) and distances scale
idx=np.argpartition(D,2,axis=0)[:3]
print("D range", D.min(), D.max(), "mean", D.mean())
print("group sizes", np.bincount(gtr))
```

```
script: scripts/step05.py
exit code: 0   time: 2.15 s
--- stdout ---
k=3: maj==gte 0.938, fires 0
k=5: maj==gte 0.875, fires 0
k=7: maj==gte 0.771, fires 0
D range 3.5762296941789344 83.32043688800469 mean 29.41976746052616
group sizes [48 72 51 50 80 39 44]

```

## run_python correct mode computation, recount changes

```python
import math, numpy as np, movement_lab
from movement_lab import vote_links, dist, standardize, folds, load, hits, name_groups
exec(open('best.py').read())

def knn_correct(Qt,Qe,gtr,gte,k):
    D=dist(Qt,Qe,manhattan=True)
    idx=np.argpartition(D,k-1,axis=0)[:k]
    lab=gtr[idx]                      # k x Nte
    C=(lab[:,:,None]==np.arange(7)[None,None,:]).sum(0)   # 7 x Nte counts
    s=np.sort(C,axis=0)
    maj=s[-1].argmax(0)
    change=(maj!=gte)&(s[-1]>s[-2])
    return np.where(change,maj,gte), change

X,y,child=load("autocorr")
tot=0; chg=0; right=0; wrong=0
for seed in (1,):
    for te in folds(child,seed,k=9):
        tr=np.setdiff1d(np.arange(len(y)),te)
        Ztr,Zte=standardize(X[tr],X[te])
        Qt,Qe=_qnorm(Ztr,Zte,2.5)
        gtr,gte=vote_links(Qt,Qe,seed,maps=30,size=8,passes=100)
        gte2,ch=knn_correct(Qt,Qe,gtr,gte,3)
        nm=np.append(name_groups(gtr,y[tr]),np.zeros(7,int))
        base_ok=nm[np.minimum(gte,6)]==y[te]; new_ok=nm[np.minimum(gte2,6)]==y[te]
        tot+=len(te); chg+=ch.sum(); right+=int((ch&new_ok).sum()); wrong+=int((ch&~new_ok).sum())
print("test",tot,"changed",chg,"changed->right",right,"changed->wrong",wrong)
```

```
script: scripts/step06.py
exit code: 1   time: 2.14 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_577/scripts/step06.py", line 23, in <module>
    gte2,ch=knn_correct(Qt,Qe,gtr,gte,3)
            ~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_577/scripts/step06.py", line 12, in knn_correct
    change=(maj!=gte)&(s[-1]>s[-2])
           ~~~~~~~~~~^^~~~~~~~~~~~~
ValueError: operands could not be broadcast together with shapes (48,) (7,) 

```

## run_python fixed mode, recount changes on autocorr seed 1

```python
import math, numpy as np, movement_lab
from movement_lab import vote_links, dist, standardize, folds, load, name_groups
exec(open('best.py').read())

def knn_correct(Qt,Qe,gtr,gte,k):
    D=dist(Qt,Qe,manhattan=True)
    idx=np.argpartition(D,k-1,axis=0)[:k]
    lab=gtr[idx]                                   # (k, Nte)
    C=(lab[:,:,None]==np.arange(7)[None,None,:]).sum(0)   # (Nte, 7)
    s=np.sort(C,axis=1)
    maj=s[:,-1].argmax(1)
    change=(maj!=gte)&(s[:,-1]>s[:,-2])
    return np.where(change,maj,gte), change

X,y,child=load("autocorr")
tot=0; chg=0; right=0; wrong=0
for seed in (1,):
    for te in folds(child,seed,k=9):
        tr=np.setdiff1d(np.arange(len(y)),te)
        Ztr,Zte=standardize(X[tr],X[te])
        Qt,Qe=_qnorm(Ztr,Zte,2.5)
        gtr,gte=vote_links(Qt,Qe,seed,maps=30,size=8,passes=100)
        gte2,ch=knn_correct(Qt,Qe,gtr,gte,3)
        nm=np.append(name_groups(gtr,y[tr]),np.zeros(7,int))
        base_ok=nm[np.minimum(gte,6)]==y[te]; new_ok=nm[np.minimum(gte2,6)]==y[te]
        tot+=len(te); chg+=ch.sum(); right+=int((ch&new_ok).sum()); wrong+=int((ch&~new_ok).sum())
print("test",tot,"changed",chg,"changed->right",right,"changed->wrong",wrong)
```

```
script: scripts/step07.py
exit code: 1   time: 2.16 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_577/scripts/step07.py", line 23, in <module>
    gte2,ch=knn_correct(Qt,Qe,gtr,gte,3)
            ~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_577/scripts/step07.py", line 11, in knn_correct
    maj=s[:,-1].argmax(1)
numpy.exceptions.AxisError: axis 1 is out of bounds for array of dimension 1

```

## run_python count k-NN corrections and their effect, autocorr seed 1

```python
import math, numpy as np, movement_lab
from movement_lab import vote_links, dist, standardize, folds, load, name_groups
exec(open('best.py').read())

def knn_correct(Qt,Qe,gtr,gte,k):
    D=dist(Qt,Qe,manhattan=True)
    idx=np.argpartition(D,k-1,axis=0)[:k]
    lab=gtr[idx]                                       # (k, Nte)
    C=(lab[:,:,None]==np.arange(7)[None,None,:]).sum(0) # (Nte, 7) counts
    s=np.sort(C,axis=1)
    maj=C.argmax(1)
    change=(maj!=gte)&(s[:,-1]>s[:,-2])
    return np.where(change,maj,gte), change

X,y,child=load("autocorr")
tot=0; chg=0; right=0; wrong=0
for seed in (1,):
    for te in folds(child,seed,k=9):
        tr=np.setdiff1d(np.arange(len(y)),te)
        Ztr,Zte=standardize(X[tr],X[te])
        Qt,Qe=_qnorm(Ztr,Zte,2.5)
        gtr,gte=vote_links(Qt,Qe,seed,maps=30,size=8,passes=100)
        gte2,ch=knn_correct(Qt,Qe,gtr,gte,3)
        nm=np.append(name_groups(gtr,y[tr]),np.zeros(7,int))
        base_ok=nm[np.minimum(gte,6)]==y[te]; new_ok=nm[np.minimum(gte2,6)]==y[te]
        tot+=len(te); chg+=ch.sum(); right+=int((ch&new_ok).sum()); wrong+=int((ch&~new_ok).sum())
print("test",tot,"changed",chg,"changed->right",right,"changed->wrong",wrong)
```

```
script: scripts/step08.py
exit code: 0   time: 19.1 s
--- stdout ---
test 432 changed 25 changed->right 12 changed->wrong 13

```

## run_python write candidate file

```python
code = open('best.py').read()
add = '''

def _knn_fix(Qtr, Qte, gtr, gte, k=3):
    """Replace a test row's group by the unique majority group of its k nearest
    training rows (Manhattan distance on the quantile-normalized features)."""
    from movement_lab import dist
    D = dist(Qtr, Qte, manhattan=True)
    idx = np.argpartition(D, min(k, D.shape[0]) - 1, axis=0)[:k]
    lab = gtr[idx]                                        # (k, Nte)
    C = (lab[:, :, None] == np.arange(7)[None, None, :]).sum(0)   # (Nte, 7) counts
    s = np.sort(C, axis=1)
    maj = C.argmax(1)
    change = (maj != gte) & (s[:, -1] > s[:, -2])          # unique majority only
    return np.where(change, maj, gte)
'''
new = code.replace("def cluster(Ztr, Zte, seed):", add + "\n\ndef cluster(Ztr, Zte, seed):")
new = new.replace("    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)",
                  "    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)\n"
                  "    return gtr, _knn_fix(Ztr, Zte, gtr, gte, 3)")
open('candidate.py','w').write(new)
print(new[-500:])
```

```
script: scripts/step09.py
exit code: 0   time: 0.03 s
--- stdout ---
= gtr[idx]                                        # (k, Nte)
    C = (lab[:, :, None] == np.arange(7)[None, None, :]).sum(0)   # (Nte, 7) counts
    s = np.sort(C, axis=1)
    maj = C.argmax(1)
    change = (maj != gte) & (s[:, -1] > s[:, -2])          # unique majority only
    return np.where(change, maj, gte)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return gtr, _knn_fix(Ztr, Zte, gtr, gte, 3)

```

## read_file candidate.py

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




def _knn_fix(Qtr, Qte, gtr, gte, k=3):
    """Replace a test row's group by the unique majority group of its k nearest
    training rows (Manhattan distance on the quantile-normalized features)."""
    from movement_lab import dist
    D = dist(Qtr, Qte, manhattan=True)
    idx = np.argpartition(D, min(k, D.shape[0]) - 1, axis=0)[:k]
    lab = gtr[idx]                                        # (k, Nte)
    C = (lab[:, :, None] == np.arange(7)[None, None, :]).sum(0)   # (Nte, 7) counts
    s = np.sort(C, axis=1)
    maj = C.argmax(1)
    change = (maj != gte) & (s[:, -1] > s[:, -2])          # unique majority only
    return np.where(change, maj, gte)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return gtr, _knn_fix(Ztr, Zte, gtr, gte, 3)
```

## score best vote_links + k-NN majority correction (k=3, unique majority, Manhattan on qnorm features)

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


def _knn_fix(Qtr, Qte, gtr, gte, k=3):
    """Replace a test row's group by the unique majority group of its k nearest
    training rows (Manhattan distance on the quantile-normalized features)."""
    from movement_lab import dist
    D = dist(Qtr, Qte, manhattan=True)
    idx = np.argpartition(D, min(k, D.shape[0]) - 1, axis=0)[:k]
    lab = gtr[idx]                                        # (k, Nte)
    C = (lab[:, :, None] == np.arange(7)[None, None, :]).sum(0)   # (Nte, 7) counts
    s = np.sort(C, axis=1)
    maj = C.argmax(1)
    change = (maj != gte) & (s[:, -1] > s[:, -2])          # unique majority only
    return np.where(change, maj, gte)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return gtr, _knn_fix(Ztr, Zte, gtr, gte, 3)
```

```
mean 0.8963, best so far 0.9009 on the same seeds: -0.0046 (standard error 0.0031; children better / worse: 10 / 17)
  rqa       0.6458  (-0.0081)
  autocorr  0.8877  (-0.0116)
  spectr    0.9861  (-0.0035)
  mix       0.9873  (-0.0012)
  tsfresh   0.9745  (+0.0012)
time 29.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: best.py's quantile-normalized 30-map vote_links, then a k-NN test-placement correction — for each test row, the unique majority group of its 3 nearest training rows (Manhattan distance on the quantile-normalized features) replaces the spectral group when they differ. The scorer gives mean 0.8963 vs the current best 0.9009 (-0.0046, standard error 0.0031, 10 children better / 17 worse); it loses on rqa (-0.008) and autocorr (-0.012) and gains nothing meaningful on tsfresh (+0.001). A local diagnostic explains why: the correction fires on only ~25 of 432 test rows (5.8%) and those changes split 12 right / 13 wrong — a wash. Most likely reason: the spectral reading from the co-association vote is already consistent with the local neighborhood (the spectral embedding and the k-NN neighborhoods are driven by the same co-association structure), so there are few genuine spectral errors for the k-NN to catch, and where the two disagree the k-NN majority is not more reliable than the spectral group — the disagreement cases are exactly the ambiguous boundary rows. The idea does not improve the method; I did not rescue it with other k values or distances.
