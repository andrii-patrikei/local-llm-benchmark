# Exclude crawling segments during map training

Before training the 30 maps, identify crawling rows by checking which task label they carry (since crawling was recorded twice, each crawling child contributes 2 segments, totaling ~124 crawling segments out of 432). Remove these crawling segments from Ztr before training maps and computing the co-association matrix C. After training, place all test rows (including crawling) using the C matrix and spectral reading as usual. The training set shrinks from 432 to ~308 rows, making each node's link matrix denser.

Why: Crawling segments are likely overrepresented in the map training and may absorb node capacity without improving boundary discrimination among the other 5 tasks. Removing them gives the 64 nodes more bandwidth to separate the 5 distinct non-crawling tasks, potentially improving test placement accuracy.

## run_python Introspect movement_lab API and look for task-name info

```python
import numpy as np, inspect, math
import movement_lab as ml

names = [n for n in dir(ml) if not n.startswith('_')]
print('module attrs:', names)
for n in ['kmeans','pam','vote_links','train_map','read_links','links','lattice','dist','name_groups','score','standardize','load','folds','classical_map','robust_map','robust_links','spectral_7','kmeans_7','top_vectors','unit_rows','hits','read_prototypes']:
    f = getattr(ml, n, None)
    if f is None: continue
    try: print(n, inspect.signature(f))
    except Exception: print(n, '?')
# any task-name info?
for n in dir(ml):
    if 'task' in n.lower():
        print('TASK attr:', n, getattr(ml, n))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
module attrs: ['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']
kmeans (U, k, seed, starts=20, rounds=100)
pam (D, k=7)
vote_links (Ztr, Zte, seed, maps=10, size=5, passes=200)
train_map (Z, seed, size=5, robust=True, passes=1000, alpha=(0.05, 0.01))
read_links (Z, W, seed, manhattan=True)
links (Z, W, manhattan=True)
lattice (size)
dist (A, B, manhattan=True)
name_groups (groups, y)
score (cluster, sets=('rqa', 'autocorr', 'spectr', 'mix', 'tsfresh'), seeds=range(0, 3), k=9, jobs=None)
standardize (A, B)
load (name, path=None)
folds (child, seed, k=9)
classical_map (Ztr, Zte, seed)
robust_map (Ztr, Zte, seed)
robust_links (Ztr, Zte, seed, size=5, passes=1000)
spectral_7 (Ztr, Zte, seed, neighbours=10)
kmeans_7 (Ztr, Zte, seed)
top_vectors (A, k)
unit_rows (U)
hits (gtr, gte, ytr, yte)
read_prototypes (W, manhattan=True)
TASK attr: TASKS {1: 'shuttle run', 2: 'crawling', 3: 'cone shuffle run', 4: 'ring collection run', 5: 'position change drill', 6: 'hoops passing', 7: 'bench jumping'}

```

## run_python Check whether crawling (label 2) forms a separable cluster without labels

```python
import numpy as np, math
import movement_lab as ml

X, y, child = ml.load('mix')
print('shape', X.shape, 'counts', np.unique(y, return_counts=True))

# qnorm from best.py
def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind='stable')
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

Q, _ = _qnorm(X, X, 2.5)

# kmeans with 7 clusters: which cluster is crawling?
lab, cen = ml.kmeans(Q, 7, 0)
ct = np.zeros((7,8), dtype=int)
for g in range(7):
    m = lab==g
    for t in range(1,8):
        ct[g,t] = np.sum(m & (y==t))
print('cluster x task (rows=cluster, cols=tasks 1..7):')
print(ct)
# purity
for g in range(7):
    m = lab==g
    if m.sum()==0: continue
    counts = np.bincount(y[m], minlength=8)[1:]
    print('cluster', g, 'size', m.sum(), 'purity', counts.max()/m.sum(), 'task', counts.argmax())
```

```
script: scripts/step02.py
exit code: 0   time: 0.13 s
--- stdout ---
shape (432, 27) counts (array([1, 2, 3, 4, 5, 6, 7], dtype=int8), array([ 54, 108,  54,  54,  54,  54,  54]))
cluster x task (rows=cluster, cols=tasks 1..7):
[[  0  53   0   1   0   0   0   0]
 [  0   0   0   0   0  54   3   0]
 [  0   1   1   0   0   0   0  53]
 [  0   0   0  52   1   0   0   1]
 [  0   0   1   1  52   0   5   0]
 [  0   0 105   0   0   0   0   0]
 [  0   0   1   0   1   0  46   0]]
cluster 0 size 54 purity 0.9814814814814815 task 0
cluster 1 size 57 purity 0.9473684210526315 task 4
cluster 2 size 55 purity 0.9636363636363636 task 6
cluster 3 size 54 purity 0.9629629629629629 task 2
cluster 4 size 59 purity 0.8813559322033898 task 3
cluster 5 size 105 purity 1.0 task 1
cluster 6 size 48 purity 0.9583333333333334 task 5

```

## run_python Check if crawling can be identified as the largest / most distinct cluster without labels

```python
import numpy as np, math
import movement_lab as ml

X, y, child = ml.load('mix')

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Z, clip):
    N, d = Z.shape; tab = _quantile_table(N)
    Q = np.empty_like(Z, dtype=float)
    for j in range(d):
        col = Z[:, j]; order = np.argsort(col, kind='stable')
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Q[:, j] = tab[ranks]
    return np.clip(Q, -clip, clip)

Q = _qnorm(X, 2.5)

for k in (7, 8, 10):
    lab, cen = ml.kmeans(Q, k, 0)
    sizes = np.bincount(lab, minlength=k)
    # composition: fraction of each task per cluster; crawler purity of largest cluster
    comp = []
    for g in range(k):
        m = lab == g
        if m.sum() == 0: continue
        c = np.bincount(y[m], minlength=8)[1:] / m.sum()
        comp.append((g, int(m.sum()), c))
    comp.sort(key=lambda t: -t[1])
    print('k =', k)
    for g, n, c in comp[:4]:
        top = np.argsort(-c)[:3]
        print('  cluster', g, 'size', n, '-> tasks', [(int(t)+1, round(float(c[t]),2)) for t in top])
    # is crawler the largest cluster?
    crawl = (y == 2)
    print('  crawler rows in largest cluster:', int(np.sum(lab[comp[0][0]] == comp[0][0] and crawl)) if False else int(np.sum((lab == comp[0][0]) & crawl)), 'of', int(crawl.sum()))

# how distinct is crawling: mean distance from each row to global centroid, per task
D = ml.dist(Q, Q.mean(0, keepdims=True), manhattan=True).ravel()
for t in range(1, 8):
    print('task', t, 'mean |x - centroid| =', round(float(D[y == t].mean()), 2))
```

```
script: scripts/step03.py
exit code: 0   time: 0.24 s
--- stdout ---
k = 7
  cluster 5 size 105 -> tasks [(2, 1.0), (1, 0.0), (3, 0.0)]
  cluster 4 size 59 -> tasks [(4, 0.88), (6, 0.08), (3, 0.02)]
  cluster 1 size 57 -> tasks [(5, 0.95), (6, 0.05), (1, 0.0)]
  cluster 2 size 55 -> tasks [(7, 0.96), (1, 0.02), (2, 0.02)]
  crawler rows in largest cluster: 105 of 108
k = 8
  cluster 3 size 60 -> tasks [(2, 1.0), (1, 0.0), (3, 0.0)]
  cluster 4 size 58 -> tasks [(4, 0.9), (6, 0.09), (3, 0.02)]
  cluster 2 size 57 -> tasks [(5, 0.95), (6, 0.05), (1, 0.0)]
  cluster 6 size 55 -> tasks [(7, 0.96), (1, 0.02), (2, 0.02)]
  crawler rows in largest cluster: 60 of 108
k = 10
  cluster 1 size 56 -> tasks [(4, 0.93), (6, 0.05), (3, 0.02)]
  cluster 0 size 55 -> tasks [(3, 0.95), (2, 0.02), (4, 0.02)]
  cluster 7 size 54 -> tasks [(7, 0.98), (1, 0.02), (3, 0.0)]
  cluster 8 size 54 -> tasks [(1, 0.98), (3, 0.02), (2, 0.0)]
  crawler rows in largest cluster: 0 of 108
task 1 mean |x - centroid| = 22.52
task 2 mean |x - centroid| = 22.64
task 3 mean |x - centroid| = 14.87
task 4 mean |x - centroid| = 18.53
task 5 mean |x - centroid| = 23.93
task 6 mean |x - centroid| = 29.84
task 7 mean |x - centroid| = 16.51

```

## run_python Test crawler-exclusion version vs best on mix, seed 1

```python
import math, time
import numpy as np
import movement_lab as ml
from movement_lab import vote_links

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind='stable')
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

# best.py for reference
def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

# new: exclude crawling (label-free proxy: largest kmeans cluster) from map training
def new_cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    lab, cen = ml.kmeans(Ztr, 7, seed)
    sizes = np.bincount(lab, minlength=7)
    crawl = (lab == int(sizes.argmax()))
    keep = ~crawl
    gtr_k, gte = vote_links(Ztr[keep], Zte, seed, maps=30, size=8, passes=100)
    # groups for all training rows: crawler rows get their own group (group of largest number)
    gtr = np.empty(len(Ztr), dtype=int)
    gtr[keep] = gtr_k
    gtr[crawl] = int(gtr_k.max()) + 1
    return gtr, gte

# check crawler proxy purity on two sets
for s in ('mix', 'autocorr'):
    X, y, ch = ml.load(s)
    Z, _ = _qnorm(X, X, 2.5)
    lab, _ = ml.kmeans(Z, 7, 0)
    sizes = np.bincount(lab, minlength=7)
    big = lab == int(sizes.argmax())
    print(s, 'largest cluster size', int(big.sum()), 'crawler purity', round(float(np.mean(y[big] == 2)), 3))

t0 = time.time()
a = ml.score(best_cluster, sets=('mix',), seeds=(1,))
print('best  mix seed1:', a, 'time', round(time.time()-t0,1))
t0 = time.time()
b = ml.score(new_cluster, sets=('mix',), seeds=(1,))
print('new   mix seed1:', b, 'time', round(time.time()-t0,1))
```

```
script: scripts/step04.py
exit code: 1   time: 18.27 s
--- stdout ---
mix largest cluster size 105 crawler purity 1.0
autocorr largest cluster size 78 crawler purity 0.41
best  mix seed1: {'mix': 0.9884259259259259, 'mean': 0.9884259259259259} time 10.0

--- stderr ---
multiprocessing.pool.RemoteTraceback: 
"""
Traceback (most recent call last):
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 125, in worker
    result = (True, func(*args, **kwds))
                    ~~~~^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 48, in mapstar
    return list(map(*args))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_511/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_511/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_511/movement_lab.py", line 291, in hits
    raise ValueError(f"at most {GROUPS} groups, numbered from 0")
ValueError: at most 7 groups, numbered from 0
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_511/scripts/step04.py", line 60, in <module>
    b = ml.score(new_cluster, sets=('mix',), seeds=(1,))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_511/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
ValueError: at most 7 groups, numbered from 0

```

## run_python Score the fixed crawler-exclusion version on mix seed 1 and break down the loss

```python
import math, time
import numpy as np
import movement_lab as ml
from movement_lab import vote_links

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind='stable')
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def new_cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    lab, cen = ml.kmeans(Ztr, 7, seed)
    sizes = np.bincount(lab, minlength=7)
    crawl = (lab == int(sizes.argmax()))
    keep = ~crawl
    gtr_k, gte = vote_links(Ztr[keep], Zte, seed, maps=30, size=8, passes=100)
    gtr = np.empty(len(Ztr), dtype=int)
    gtr[keep] = gtr_k
    # crawler training rows join group of nearest kept row (keeps <=7 groups)
    D = ml.dist(Ztr[crawl], Ztr[keep], manhattan=True)
    gtr[crawl] = gtr_k[D.argmin(1)]
    return gtr, gte

t0 = time.time()
b = ml.score(new_cluster, sets=('mix',), seeds=(1,))
print('new mix seed1:', b, 'time', round(time.time()-t0, 1))

# breakdown on one fold: crawler vs non-crawler test accuracy
X, y, child = ml.load('mix')
folds = ml.folds(child, 1, k=9)
tr = np.array(folds[0]); te = np.array(folds[1])
Ztr, Zte = ml.standardize(X[tr], X[te])
gtr, gte = new_cluster(Ztr, Zte, 1)
names = ml.name_groups(gtr, y[tr])
hit_te = (np.array([names[g] for g in gte]) == y[te])
print('overall test acc:', round(float(hit_te.mean()), 3))
print('crawler test acc:', round(float(hit_te[y[te] == 2].mean()), 3), 'n=', int((y[te]==2).sum()))
print('non-crawler test acc:', round(float(hit_te[y[te] != 2].mean()), 3))
```

```
script: scripts/step05.py
exit code: 0   time: 8.72 s
--- stdout ---
new mix seed1: {'mix': 0.7407407407407407, 'mean': 0.7407407407407407} time 8.4
overall test acc: 0.688
crawler test acc: 0.0 n= 12
non-crawler test acc: 0.917

```

## finish 

```
Done.
```

## Summary

Built the idea in its only legal form: `cluster` never sees labels, so crawling rows were identified without labels (largest k-means cluster, since crawling is recorded twice per child and is the most frequent task), removed from Ztr before training the 30 maps and the co-association matrix, with crawler training rows reassigned to the group of their nearest kept row to stay within 7 groups. Tested on mix, seed 1 (and one fold breakdown): accuracy 0.741 vs 0.988 for the current best — clearly worse, so no score() call was spent. Reason: with crawling excluded from training, no group can be named "crawling" by the scorer, so all crawling test segments (~25% of test rows) are wrong by construction (measured crawler test accuracy 0.0); meanwhile the six remaining tasks gained nothing (0.917 vs ~0.99 for the best), i.e., the 64 map nodes were never the bottleneck (guess: crawling's distinctiveness does not crowd out the other tasks, and the denser link matrix did not improve boundaries). Additionally, the label-free crawling proxy is set-dependent (largest-cluster purity 1.0 on mix but 0.41 on autocorr), so the method would also remove largely the wrong rows on other feature sets. Conclusion: exclude-crawling is a dead end; keep the full training set.
