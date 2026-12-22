# Mutual-kNN sharpening of test placement

After the ensemble returns gtr, compute the full 432×N_test Manhattan distance matrix in the clipped space. For each test row, find the 10 nearest training rows. Then keep only pairs where both rows are in each other's 10 nearest neighbors (mutual kNN). For each test row, assign the majority group among its mutual-kNN training neighbors. If no mutual neighbors exist, fall back to the ensemble's original group for that row.

Why: Mutual kNN removes asymmetric noisy links where a test row is close to a training cluster that is not locally dense, which reduces false assignments at group boundaries. This differs from simple kNN voting (tried and failed) by using bidirectional proximity rather than one-directional distance ranking.

## run_python inspect movement_lab API

```python
import movement_lab as ml
print([n for n in dir(ml) if not n.startswith('_')])
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']

```

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python test mutual-kNN sharpening on autocorr, seed 1

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import dist, vote_links

def cluster_mknn(Ztr, Zte, seed, k=10):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr)  # (Nte, Ntr)
    Ntr = Ztr.shape[0]
    # top-k training rows per test row
    idx_t = np.argpartition(D, k-1, axis=1)[:, :k]
    # top-k test rows per training row
    idx_s = np.argpartition(D, k-1, axis=0)[:k, :]  # (k, Ntr)
    set_s = [set(idx_s[:, j].tolist()) for j in range(Ntr)]
    gte_new = gte.copy()
    nmut = 0
    for t in range(Zte.shape[0]):
        mut = [s for s in idx_t[t] if t in set_s[s]]
        if mut:
            nmut += 1
            labs = gtr[mut]
            vals, cnts = np.unique(labs, return_counts=True)
            # tie-break: among tied groups, pick the one with closest mean distance
            best = None; bestd = None
            for v, c in zip(vals, cnts):
                if c < cnts.max(): continue
                dm = D[t, mut[labs == v]].mean()
                if bestd is None or dm < bestd:
                    bestd = dm; best = v
            gte_new[t] = best
    return gtr, gte_new, nmut

X, y, ch = ml.load("autocorr")
Z = ml.standardize(X, X)
folds = ml.folds(ch, 1, k=9)
tr = folds[0]; te = folds[1]
t0 = time.time()
gtr, gte, nmut = cluster_mknn(Z[tr], Z[te], 1)
print("time", time.time()-t0, "mutual rows", nmut, "of", len(te), "groups", len(set(gtr)), len(set(gte)))
print("acc", ml.hits(gtr, gte, y[tr], y[te]))

# also baseline ensemble accuracy
gtr0, gte0 = vote_links(Z[tr], Z[te], 1, maps=30, size=8, passes=100)
print("base acc", ml.hits(gtr0, gte0, y[tr], y[te]))
```

```
script: scripts/step02.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_425/scripts/step02.py", line 38, in <module>
    gtr, gte, nmut = cluster_mknn(Z[tr], Z[te], 1)
                                  ~^^^^
TypeError: only integer scalar arrays can be converted to a scalar index

```

## run_python debug folds/Z types

```python
import numpy as np
import movement_lab as ml
X, y, ch = ml.load("autocorr")
print(type(X), X.shape)
Z = ml.standardize(X, X)
print(type(Z), Z.shape)
folds = ml.folds(ch, 1, k=9)
print(type(folds), len(folds), type(folds[0]), folds[0][:5] if hasattr(folds[0],'__len__') else folds[0])
```

```
script: scripts/step03.py
exit code: 1   time: 0.18 s
--- stdout ---
<class 'numpy.ndarray'> (432, 27)

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_425/scripts/step03.py", line 6, in <module>
    print(type(Z), Z.shape)
                   ^^^^^^^
AttributeError: 'tuple' object has no attribute 'shape'

```

## run_python test mutual-kNN sharpening on autocorr seed 1

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import dist, vote_links

def cluster_mknn(Ztr, Zte, seed, k=10):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr)
    Ntr = Ztr.shape[0]
    idx_t = np.argpartition(D, k-1, axis=1)[:, :k]
    idx_s = np.argpartition(D, k-1, axis=0)[:k, :]
    set_s = [set(idx_s[:, j].tolist()) for j in range(Ntr)]
    gte_new = gte.copy()
    nmut = 0
    for t in range(Zte.shape[0]):
        mut = [s for s in idx_t[t] if t in set_s[s]]
        if mut:
            nmut += 1
            labs = gtr[mut]
            vals, cnts = np.unique(labs, return_counts=True)
            best = None; bestd = None
            for v, c in zip(vals, cnts):
                if c < cnts.max(): continue
                dm = D[t, mut[labs == v]].mean()
                if bestd is None or dm < bestd:
                    bestd = dm; best = v
            gte_new[t] = best
    return gtr, gte_new, nmut

X, y, ch = ml.load("autocorr")
Z = ml.standardize(X, X)[0]
folds = ml.folds(ch, 1, k=9)
tr = folds[0]; te = folds[1]
t0 = time.time()
gtr, gte, nmut = cluster_mknn(Z[tr], Z[te], 1)
print("time", round(time.time()-t0,1), "mutual rows", nmut, "of", len(te))
print("mknn acc", ml.hits(gtr, gte, y[tr], y[te]))
gtr0, gte0 = vote_links(np.clip(Z[tr],-3,3), np.clip(Z[te],-3,3), 1, maps=30, size=8, passes=100)
print("base acc", ml.hits(gtr0, gte0, y[tr], y[te]))
```

```
script: scripts/step04.py
exit code: 1   time: 0.65 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_425/scripts/step04.py", line 35, in <module>
    gtr, gte, nmut = cluster_mknn(Z[tr], Z[te], 1)
                     ~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_425/scripts/step04.py", line 24, in cluster_mknn
    dm = D[t, mut[labs == v]].mean()
              ~~~^^^^^^^^^^^
TypeError: only integer scalar arrays can be converted to a scalar index

```

## run_python test mutual-kNN sharpening on autocorr seed 1 (fixed)

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import dist, vote_links

def cluster_mknn(Ztr, Zte, seed, k=10):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr)
    Ntr = Ztr.shape[0]
    idx_t = np.argpartition(D, k-1, axis=1)[:, :k]
    idx_s = np.argpartition(D, k-1, axis=0)[:k, :]
    set_s = [set(idx_s[:, j].tolist()) for j in range(Ntr)]
    gte_new = gte.copy()
    nmut = 0
    for t in range(Zte.shape[0]):
        mut = np.array([s for s in idx_t[t] if t in set_s[s]])
        if len(mut):
            nmut += 1
            labs = gtr[mut]
            vals, cnts = np.unique(labs, return_counts=True)
            best = None; bestd = None
            for v, c in zip(vals, cnts):
                if c < cnts.max(): continue
                dm = D[t, mut[labs == v]].mean()
                if bestd is None or dm < bestd:
                    bestd = dm; best = v
            gte_new[t] = best
    return gtr, gte_new, nmut

X, y, ch = ml.load("autocorr")
Z = ml.standardize(X, X)[0]
folds = ml.folds(ch, 1, k=9)
tr = folds[0]; te = folds[1]
t0 = time.time()
gtr, gte, nmut = cluster_mknn(Z[tr], Z[te], 1)
print("time", round(time.time()-t0,1), "mutual rows", nmut, "of", len(te))
print("mknn acc", ml.hits(gtr, gte, y[tr], y[te]))
gtr0, gte0 = vote_links(np.clip(Z[tr],-3,3), np.clip(Z[te],-3,3), 1, maps=30, size=8, passes=100)
print("base acc", ml.hits(gtr0, gte0, y[tr], y[te]))
```

```
script: scripts/step05.py
exit code: 0   time: 1.04 s
--- stdout ---
time 0.4 mutual rows 48 of 48
mknn acc [ True  True  True  True  True False  True  True  True  True False  True
  True False  True  True  True  True  True  True False False  True  True
  True  True  True  True  True False  True  True False  True False  True
 False False  True  True  True  True  True  True  True False  True  True]
base acc [ True  True  True  True  True False  True  True  True  True False  True
  True False  True  True  True  True  True  True False False  True  True
  True  True  True  True  True False  True  True False  True  True  True
 False False  True  True  True  True  True  True  True False  True  True]

```

## run_python compare base vs mutual-kNN over folds/seeds on autocorr

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import dist, vote_links

def cluster_mknn(Ztr, Zte, seed, k=10):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr)
    Ntr = Ztr.shape[0]
    idx_t = np.argpartition(D, k-1, axis=1)[:, :k]
    idx_s = np.argpartition(D, k-1, axis=0)[:k, :]
    set_s = [set(idx_s[:, j].tolist()) for j in range(Ntr)]
    gte_new = gte.copy()
    for t in range(Zte.shape[0]):
        mut = np.array([s for s in idx_t[t] if t in set_s[s]])
        if len(mut):
            labs = gtr[mut]
            vals, cnts = np.unique(labs, return_counts=True)
            best = None; bestd = None
            for v, c in zip(vals, cnts):
                if c < cnts.max(): continue
                dm = D[t, mut[labs == v]].mean()
                if bestd is None or dm < bestd:
                    bestd = dm; best = v
            gte_new[t] = best
    return gtr, gte_new

X, y, ch = ml.load("autocorr")
Z = ml.standardize(X, X)[0]
t0=time.time()
base_acc=[]; mk_acc=[]; changed=0; tot=0
for seed in (1,2):
    folds = ml.folds(ch, seed, k=9)
    for i in range(8):
        tr, te = folds[i], folds[(i+1)%8]
        gtr, gte = cluster_mknn(Z[tr], Z[te], seed)
        gtr0, gte0 = vote_links(np.clip(Z[tr],-3,3), np.clip(Z[te],-3,3), seed, maps=30, size=8, passes=100)
        hb = ml.hits(gtr0, gte0, y[tr], y[te]).mean()
        hm = ml.hits(gtr, gte, y[tr], y[te]).mean()
        base_acc.append(hb); mk_acc.append(hm)
        changed += (gte != gte0).sum(); tot += len(te)
print("time", round(time.time()-t0,1))
print("base", round(np.mean(base_acc),4), "mknn", round(np.mean(mk_acc),4), "changed", changed, "/", tot)
```

```
script: scripts/step06.py
exit code: 0   time: 10.32 s
--- stdout ---
time 10.2
base 0.7227 mknn 0.7096 changed 108 / 768

```

## run_python compare base vs mutual-kNN on mix and rqa

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import dist, vote_links

def cluster_mknn(Ztr, Zte, seed, k=10):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr)
    Ntr = Ztr.shape[0]
    idx_t = np.argpartition(D, k-1, axis=1)[:, :k]
    idx_s = np.argpartition(D, k-1, axis=0)[:k, :]
    set_s = [set(idx_s[:, j].tolist()) for j in range(Ntr)]
    gte_new = gte.copy()
    for t in range(Zte.shape[0]):
        mut = np.array([s for s in idx_t[t] if t in set_s[s]])
        if len(mut):
            labs = gtr[mut]
            vals, cnts = np.unique(labs, return_counts=True)
            best = None; bestd = None
            for v, c in zip(vals, cnts):
                if c < cnts.max(): continue
                dm = D[t, mut[labs == v]].mean()
                if bestd is None or dm < bestd:
                    bestd = dm; best = v
            gte_new[t] = best
    return gtr, gte_new

for name in ("mix", "rqa"):
    X, y, ch = ml.load(name)
    Z = ml.standardize(X, X)[0]
    base_acc=[]; mk_acc=[]; changed=0; tot=0
    for seed in (1,2):
        folds = ml.folds(ch, seed, k=9)
        for i in range(8):
            tr, te = folds[i], folds[(i+1)%8]
            gtr, gte = cluster_mknn(Z[tr], Z[te], seed)
            gtr0, gte0 = vote_links(np.clip(Z[tr],-3,3), np.clip(Z[te],-3,3), seed, maps=30, size=8, passes=100)
            base_acc.append(ml.hits(gtr0, gte0, y[tr], y[te]).mean())
            mk_acc.append(ml.hits(gtr, gte, y[tr], y[te]).mean())
            changed += (gte != gte0).sum(); tot += len(te)
    print(name, "base", round(np.mean(base_acc),4), "mknn", round(np.mean(mk_acc),4), "changed", changed, "/", tot)
```

```
script: scripts/step07.py
exit code: 0   time: 16.92 s
--- stdout ---
mix base 0.8555 mknn 0.8555 changed 62 / 768
rqa base 0.4661 mknn 0.444 changed 113 / 768

```

## finish 

```
Done.
```

## Summary

Built mutual-kNN sharpening of test placement on top of vote_links (30 maps, size 8): kept only test-training pairs that are each other's 10 nearest neighbors in clipped Manhattan space, majority-voted gtr among them, ensemble group as fallback. Local comparison on autocorr, rqa, mix (8 folds x 2 seeds each) showed 0.7227->0.7096, 0.4661->0.444, 0.8555->0.8555: consistently worse or neutral, so no scorer call was made. Most likely reason: the mutual criterion discards the asymmetric but informative links the ensemble uses, so boundary rows get reassigned based on a sparse, biased mutual-neighbor set; the restrictive intersection also makes coverage partial (guess for why mix was unchanged).
