# Feature-set stratified co-association voting

Split the 27 columns into 5 deterministic balanced folds of 5 or 6 features. For each fold, run vote_links with maps=12, size=8, passes=100, and retain each call's training and test group labels. Build a co-association matrix from these five runs and assign training and test rows with pam on the transformed similarity. Do not use the feature-set labels anywhere.

Why: Feature subsets are strongly correlated because they come from the same 8 motion segments; stratified votes should add diverse distance views while averaging out weak or noisy columns.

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
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python Time and sanity-check stratified co-association cluster on autocorr, one fold

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, vote_links

def strat_cluster(Ztr, Zte, seed, maps=12):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, d = Ztr.shape
    m = len(Zte)
    from movement_lab import pam
    Ctr = np.zeros((n, n))
    R = np.zeros((n, m))
    nr = 5
    for j in range(nr):
        cols = np.arange(j, d, nr)
        lab, lte = vote_links(Ztr[:, cols], Zte[:, cols], seed, maps=maps, size=8, passes=100)
        Ctr += (lab[:, None] == lab[None, :])
        R += (lab[:, None] == lte[None, :])
    Ctr /= nr; R /= nr
    lab_tr = pam(1.0 - Ctr, 7)
    G = np.zeros((7, m))
    for g in range(7):
        sel = lab_tr == g
        if sel.any():
            G[g] = R[sel].sum(0)
    lab_te = G.argmax(0)
    return lab_tr, lab_te

X, y, child = load("autocorr")
f = folds(child, 1)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

t0 = time.time()
gtr, gte = strat_cluster(Ztr, Zte, 1)
print("strat time", round(time.time() - t0, 1), "groups tr", len(set(gtr.tolist())), "te", len(set(gte.tolist())))

t0 = time.time()
g2 = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
print("best time", round(time.time() - t0, 1), "groups", len(set(g2[0].tolist())), len(set(g2[1].tolist())))

from movement_lab import hits
print("strat acc", hits(gtr, gte, y[tr], y[te]))
print("best acc", hits(g2[0], g2[1], y[tr], y[te]))
```

```
script: scripts/step01.py
exit code: 0   time: 3.53 s
--- stdout ---
strat time 1.4 groups tr 7 te 7
best time 1.9 groups 7 7
strat acc [False  True False  True  True  True  True  True  True  True  True  True
  True  True  True  True  True False  True  True  True  True  True False
  True  True  True  True  True  True False  True  True  True  True  True
  True  True False  True False  True False  True  True  True False False]
best acc [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]

```

## run_python Compare test-assignment variants (sum-R, 1-NN, mean-R) against best on 2 sets x 3 folds

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, vote_links, pam, hits

def build(Ztr, Zte, seed, maps=12, nr=5):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, d = Ztr.shape
    m = len(Zte)
    Ctr = np.zeros((n, n)); R = np.zeros((n, m)); labs=[]; ltes=[]
    for j in range(nr):
        cols = np.arange(j, d, nr)
        lab, lte = vote_links(Ztr[:, cols], Zte[:, cols], seed, maps=maps, size=8, passes=100)
        labs.append(lab); ltes.append(lte)
        Ctr += (lab[:, None] == lab[None, :])
        R += (lab[:, None] == lte[None, :])
    return Ctr/nr, R/nr, labs, ltes

def variant_A(Ctr, R, labs, ltes):     # pam + sum of R per cluster
    lab_tr = pam(1.0 - Ctr, 7)
    G = np.zeros((7, len(R)))
    for g in range(7):
        sel = lab_tr == g
        if sel.any(): G[g] = R[sel].sum(0)
    return lab_tr, G.argmax(0)

def variant_B(Ctr, R, labs, ltes):     # pam + per-run majority vote
    lab_tr = pam(1.0 - Ctr, 7)
    votes = np.zeros((len(ltes), len(R)))
    for lab, lte in zip(labs, ltes):
        for g in range(7):
            sel = lab == g
            if sel.any():
                # map this run's label to cluster g's dominant label? simpler: vote for label lte
                pass
        # map each run label to cluster via most common lab among rows with that label
        mapping = {}
        for l in np.unique(lte):
            pass
        # use lab groups: for each cluster, find dominant run-label
        from collections import Counter
        cl = Counter()
        for l in np.unique(lte):
            rows = ltes is None
        # simpler: for each run, label -> cluster by majority of lab rows sharing that label
        m = {}
        for l in range(lte.max()+1):
            pass
        # fallback: assign test row to cluster of training row with same run-label majority
        # do: for run index i, for each label value v, find lab rows with lab==v? no, lte labels are separate
        # proper: run's test label v corresponds to rows lte==v in test; map v to cluster by comparing with lab partition via co-occurrence? Instead: vote = cluster of training rows that share run-label? Not defined.
        return lab_tr, None
    return lab_tr, None

def variant_C(Ctr, R, labs, ltes):     # pam + 1-NN in co-association space
    lab_tr = pam(1.0 - Ctr, 7)
    best = R.argmax(0)
    return lab_tr, lab_tr[best]

def variant_D(Ctr, R, labs, ltes):     # pam + mean R per cluster (size-normalised)
    lab_tr = pam(1.0 - Ctr, 7)
    G = np.zeros((7, len(R)))
    for g in range(7):
        sel = lab_tr == g
        if sel.any(): G[g] = R[sel].sum(0) / sel.sum()
    return lab_tr, G.argmax(0)

results = {k: [] for k in "ABCD"}
results["best"] = []
for s in ("autocorr", "rqa"):
    X, y, child = load(s)
    for seed in (1, 2):
        for f in folds(child, seed)[:3]:
            te = f; tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            Ctr, R, labs, ltes = build(Ztr, Zte, seed)
            for name, fn in (("A", variant_A), ("C", variant_C), ("D", variant_D)):
                gtr, gte = fn(Ctr, R, labs, ltes)
                results[name].append(hits(gtr, gte, y[tr], y[te]).mean())
            gb = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)
            results["best"].append(hits(gb[0], gb[1], y[tr], y[te]).mean())

for k, v in results.items():
    print(k, round(float(np.mean(v)), 4), len(v))
```

```
script: scripts/step02.py
exit code: 1   time: 1.4 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_243/scripts/step02.py", line 77, in <module>
    gtr, gte = fn(Ctr, R, labs, ltes)
               ~~^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_243/scripts/step02.py", line 23, in variant_A
    if sel.any(): G[g] = R[sel].sum(0)
                  ~^^^
ValueError: could not broadcast input array from shape (48,) into shape (384,)

```

## run_python Compare test-assignment variants A/C/D against best on 2 sets x 3 folds x 2 seeds

```python
import numpy as np
from movement_lab import load, standardize, folds, vote_links, pam, hits

def build(Ztr, Zte, seed, maps=12, nr=5):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, d = Ztr.shape
    Ctr = np.zeros((n, n)); R = np.zeros((n, len(Zte))); labs=[]; ltes=[]
    for j in range(nr):
        cols = np.arange(j, d, nr)
        lab, lte = vote_links(Ztr[:, cols], Zte[:, cols], seed, maps=maps, size=8, passes=100)
        labs.append(lab); ltes.append(lte)
        Ctr += (lab[:, None] == lab[None, :])
        R += (lab[:, None] == lte[None, :])
    return Ctr/nr, R/nr, labs, ltes

def variant_A(Ctr, R):
    lab_tr = pam(1.0 - Ctr, 7)
    G = np.zeros((7, R.shape[1]))
    for g in range(7):
        sel = lab_tr == g
        if sel.any(): G[g] = R[sel].sum(0)
    return lab_tr, G.argmax(0)

def variant_C(Ctr, R):
    lab_tr = pam(1.0 - Ctr, 7)
    return lab_tr, lab_tr[R.argmax(0)]

def variant_D(Ctr, R):
    lab_tr = pam(1.0 - Ctr, 7)
    G = np.zeros((7, R.shape[1]))
    for g in range(7):
        sel = lab_tr == g
        if sel.any(): G[g] = R[sel].sum(0) / sel.sum()
    return lab_tr, G.argmax(0)

results = {k: [] for k in "ACD"}
results["best"] = []
for s in ("autocorr", "rqa"):
    X, y, child = load(s)
    for seed in (1, 2):
        for f in folds(child, seed)[:3]:
            te = f; tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            Ctr, R, _, _ = build(Ztr, Zte, seed)
            for name, fn in (("A", variant_A), ("C", variant_C), ("D", variant_D)):
                gtr, gte = fn(Ctr, R)
                results[name].append(hits(gtr, gte, y[tr], y[te]).mean())
            gb = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)
            results["best"].append(hits(gb[0], gb[1], y[tr], y[te]).mean())

for k, v in results.items():
    print(k, round(float(np.mean(v)), 4), "n=", len(v))
```

```
script: scripts/step03.py
exit code: 0   time: 38.2 s
--- stdout ---
A 0.6806 n= 12
C 0.6823 n= 12
D 0.691 n= 12
best 0.7708 n= 12

```

## run_python Diagnose: training cluster quality vs test assignment; control with vote_links on all features

```python
import numpy as np
from movement_lab import load, standardize, folds, vote_links, pam, hits

def ari(a, b):
    from collections import Counter
    n = len(a); ca = Counter(a); cb = Counter(b)
    pairs = Counter(zip(a, b))
    sa = sum(v*(v-1)//2 for v in ca.values()); sb = sum(v*(v-1)//2 for v in cb.values())
    s = sum(v*(v-1)//2 for v in pairs.values())
    tot = n*(n-1)//2
    exp = sa*sb/tot
    return (s-exp)/(0.5*(sa+sb)-exp) if (0.5*(sa+sb)-exp) != 0 else 0.0

def build(Ztr, Zte, seed, maps=12, nr=5):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, d = Ztr.shape
    Ctr = np.zeros((n, n)); R = np.zeros((n, len(Zte)))
    for j in range(nr):
        cols = np.arange(j, d, nr)
        lab, lte = vote_links(Ztr[:, cols], Zte[:, cols], seed, maps=maps, size=8, passes=100)
        Ctr += (lab[:, None] == lab[None, :]); R += (lab[:, None] == lte[None, :])
    return Ctr/nr, R/nr

rows = []
for s in ("autocorr", "rqa"):
    X, y, child = load(s)
    for seed in (1, 2):
        for f in folds(child, seed)[:3]:
            te = f; tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            A, B = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
            Ctr, R = build(A, B, seed)
            lab_tr = pam(1.0 - Ctr, 7)
            # test assignment D (mean R)
            G = np.zeros((7, R.shape[1]))
            for g in range(7):
                sel = lab_tr == g
                if sel.any(): G[g] = R[sel].sum(0)/sel.sum()
            gte = G.argmax(0)
            # control: vote_links 12 maps on ALL features
            c12 = vote_links(A, B, seed, maps=12, size=8, passes=100)
            c30 = vote_links(A, B, seed, maps=30, size=8, passes=100)
            rows.append((ari(lab_tr, y[tr]), hits(lab_tr, y[tr]).mean(),
                         hits(lab_tr, gte).mean(), hits(c12[0], c12[1]).mean(), hits(c30[0], c30[1]).mean()))
rows = np.array(rows)
names = ["train ARI", "train hits", "strat test hits", "vl12 all-feat test", "vl30 all-feat test"]
for nm, col in zip(names, rows.T):
    print(nm, round(float(col.mean()), 3))
```

```
script: scripts/step04.py
exit code: 1   time: 3.81 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_243/scripts/step04.py", line 43, in <module>
    rows.append((ari(lab_tr, y[tr]), hits(lab_tr, y[tr]).mean(),
                                     ~~~~^^^^^^^^^^^^^^^
TypeError: hits() missing 2 required positional arguments: 'ytr' and 'yte'

```

## run_python Diagnose training quality and controls (fixed hits call)

```python
import numpy as np
from movement_lab import load, standardize, folds, vote_links, pam, hits

def ari(a, b):
    from collections import Counter
    n = len(a); ca = Counter(a); cb = Counter(b)
    pairs = Counter(zip(a, b))
    sa = sum(v*(v-1)//2 for v in ca.values()); sb = sum(v*(v-1)//2 for v in cb.values())
    s = sum(v*(v-1)//2 for v in pairs.values())
    tot = n*(n-1)//2
    exp = sa*sb/tot
    return (s-exp)/(0.5*(sa+sb)-exp) if (0.5*(sa+sb)-exp) != 0 else 0.0

def build(Ztr, Zte, seed, maps=12, nr=5):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, d = Ztr.shape
    Ctr = np.zeros((n, n)); R = np.zeros((n, len(Zte)))
    for j in range(nr):
        cols = np.arange(j, d, nr)
        lab, lte = vote_links(Ztr[:, cols], Zte[:, cols], seed, maps=maps, size=8, passes=100)
        Ctr += (lab[:, None] == lab[None, :]); R += (lab[:, None] == lte[None, :])
    return Ctr/nr, R/nr

rows = []
for s in ("autocorr", "rqa"):
    X, y, child = load(s)
    for seed in (1, 2):
        for f in folds(child, seed)[:3]:
            te = f; tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            A, B = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
            Ctr, R = build(A, B, seed)
            lab_tr = pam(1.0 - Ctr, 7)
            G = np.zeros((7, R.shape[1]))
            for g in range(7):
                sel = lab_tr == g
                if sel.any(): G[g] = R[sel].sum(0)/sel.sum()
            gte = G.argmax(0)
            c12 = vote_links(A, B, seed, maps=12, size=8, passes=100)
            c30 = vote_links(A, B, seed, maps=30, size=8, passes=100)
            rows.append((ari(lab_tr, y[tr]), hits(lab_tr, lab_tr, y[tr], y[tr]).mean(),
                         hits(lab_tr, gte, y[tr], y[te]).mean(), hits(c12[0], c12[1], y[tr], y[te]).mean(), hits(c30[0], c30[1], y[tr], y[te]).mean()))
rows = np.array(rows)
names = ["train ARI", "train hits", "strat test hits", "vl12 all-feat test", "vl30 all-feat test"]
for nm, col in zip(names, rows.T):
    print(nm, round(float(col.mean()), 3))
```

```
script: scripts/step05.py
exit code: 0   time: 42.17 s
--- stdout ---
train ARI 0.449
train hits 0.694
strat test hits 0.691
vl12 all-feat test 0.764
vl30 all-feat test 0.771

```

## run_python Test alternative similarity transforms (spectral, squared) and per-set breakdown

```python
import numpy as np
from movement_lab import load, standardize, folds, vote_links, pam, hits, top_vectors, unit_rows, dist

def build(Ztr, Zte, seed, maps=12, nr=5):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, d = Ztr.shape
    Ctr = np.zeros((n, n)); R = np.zeros((n, len(Zte)))
    for j in range(nr):
        cols = np.arange(j, d, nr)
        lab, lte = vote_links(Ztr[:, cols], Zte[:, cols], seed, maps=maps, size=8, passes=100)
        Ctr += (lab[:, None] == lab[None, :]); R += (lab[:, None] == lte[None, :])
    return Ctr/nr, R/nr

def test_assign(R, lab_tr):
    G = np.zeros((7, R.shape[1]))
    for g in range(7):
        sel = lab_tr == g
        if sel.any(): G[g] = R[sel].sum(0)/sel.sum()
    return G.argmax(0)

res = {"1-C": [], "1-C^2": [], "spectral": [], "best": []}
per_set = {"1-C": [], "best": []}
for s in ("autocorr", "rqa"):
    X, y, child = load(s)
    for seed in (1, 2):
        for f in folds(child, seed)[:3]:
            te = f; tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            A, B = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
            C, R = build(A, B, seed)
            for name, D in (("1-C", 1-C), ("1-C^2", 1-C*C)):
                lab_tr = pam(D, 7)
                res[name].append(hits(lab_tr, test_assign(R, lab_tr), y[tr], y[te]).mean())
                if name == "1-C": per_set[s].append(hits(lab_tr, test_assign(R, lab_tr), y[tr], y[te]).mean())
            U = unit_rows(top_vectors(C, 7)[1])
            lab_tr = pam(dist(U, U, False), 7)
            res["spectral"].append(hits(lab_tr, test_assign(R, lab_tr), y[tr], y[te]).mean())
            c30 = vote_links(A, B, seed, maps=30, size=8, passes=100)
            res["best"].append(hits(c30[0], c30[1], y[tr], y[te]).mean())
            per_set["best"].append(hits(c30[0], c30[1], y[tr], y[te]).mean())

for k, v in res.items(): print(k, round(float(np.mean(v)), 4))
print("per set 1-C:", {k: round(float(np.mean(v)),3) for k,v in per_set.items() if k!="best"})
print("per set best:", {k: round(float(np.mean(v)),3) for k,v in per_set.items() if k!="1-C"})
```

```
script: scripts/step06.py
exit code: 1   time: 1.1 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_243/scripts/step06.py", line 34, in <module>
    if name == "1-C": per_set[s].append(hits(lab_tr, test_assign(R, lab_tr), y[tr], y[te]).mean())
                      ~~~~~~~^^^
KeyError: 'autocorr'

```

## run_python Alternative similarity transforms and per-set breakdown (fixed dict)

```python
import numpy as np
from collections import defaultdict
from movement_lab import load, standardize, folds, vote_links, pam, hits, top_vectors, unit_rows, dist

def build(Ztr, Zte, seed, maps=12, nr=5):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, d = Ztr.shape
    Ctr = np.zeros((n, n)); R = np.zeros((n, len(Zte)))
    for j in range(nr):
        cols = np.arange(j, d, nr)
        lab, lte = vote_links(Ztr[:, cols], Zte[:, cols], seed, maps=maps, size=8, passes=100)
        Ctr += (lab[:, None] == lab[None, :]); R += (lab[:, None] == lte[None, :])
    return Ctr/nr, R/nr

def test_assign(R, lab_tr):
    G = np.zeros((7, R.shape[1]))
    for g in range(7):
        sel = lab_tr == g
        if sel.any(): G[g] = R[sel].sum(0)/sel.sum()
    return G.argmax(0)

res = defaultdict(list); per_set = defaultdict(lambda: defaultdict(list))
for s in ("autocorr", "rqa"):
    X, y, child = load(s)
    for seed in (1, 2):
        for f in folds(child, seed)[:3]:
            te = f; tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            A, B = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
            C, R = build(A, B, seed)
            for name, D in (("1-C", 1-C), ("1-C^2", 1-C*C)):
                lab_tr = pam(D, 7)
                res[name].append(hits(lab_tr, test_assign(R, lab_tr), y[tr], y[te]).mean())
                per_set[s][name].append(hits(lab_tr, test_assign(R, lab_tr), y[tr], y[te]).mean())
            U = unit_rows(top_vectors(C, 7)[1])
            lab_tr = pam(dist(U, U, False), 7)
            res["spectral"].append(hits(lab_tr, test_assign(R, lab_tr), y[tr], y[te]).mean())
            per_set[s]["spectral"].append(hits(lab_tr, test_assign(R, lab_tr), y[tr], y[te]).mean())
            c30 = vote_links(A, B, seed, maps=30, size=8, passes=100)
            res["best"].append(hits(c30[0], c30[1], y[tr], y[te]).mean())
            per_set[s]["best"].append(hits(c30[0], c30[1], y[tr], y[te]).mean())

for k in ("1-C", "1-C^2", "spectral", "best"):
    print(k, round(float(np.mean(res[k])), 4))
for s in ("autocorr", "rqa"):
    print(s, {k: round(float(np.mean(v)),3) for k, v in per_set[s].items()})
```

```
script: scripts/step07.py
exit code: 0   time: 33.48 s
--- stdout ---
1-C 0.691
1-C^2 0.6753
spectral 0.6736
best 0.7708
autocorr {'1-C': 0.806, '1-C^2': 0.795, 'spectral': 0.788, 'best': 0.92}
rqa {'1-C': 0.576, '1-C^2': 0.556, 'spectral': 0.559, 'best': 0.622}

```

## score Feature-set stratified co-association voting: 5 column folds x vote_links(12 maps), pam on 1-C, test by mean cross co-association per cluster

```python
import numpy as np
from movement_lab import vote_links, pam


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, d = Ztr.shape
    nr = 5
    Ctr = np.zeros((n, n))          # co-association of training rows over the 5 runs
    R = np.zeros((n, len(Zte)))     # cross co-association: train row x test row
    for j in range(nr):
        cols = np.arange(j, d, nr)  # deterministic balanced folds: 6,6,5,5,5 columns
        lab, lte = vote_links(Ztr[:, cols], Zte[:, cols], seed, maps=12, size=8, passes=100)
        Ctr += (lab[:, None] == lab[None, :])
        R += (lab[:, None] == lte[None, :])
    Ctr /= nr
    R /= nr
    lab_tr = pam(1.0 - Ctr, 7)      # pam on the transformed similarity (distance)
    G = np.zeros((7, len(Zte)))     # per-row test assignment: mean cross co-association
    for g in range(7):              # of the cluster's training rows; no test-test dependence
        sel = lab_tr == g
        if sel.any():
            G[g] = R[sel].sum(0) / sel.sum()
    return lab_tr, G.argmax(0)
```

```
mean 0.8127, best so far 0.8944 on the same seeds: -0.0817 (standard error 0.0075; children better / worse: 1 / 52)
  rqa       0.5741  (-0.0637)
  autocorr  0.7986  (-0.1076)
  spectr    0.8762  (-0.1053)
  mix       0.9062  (-0.0718)
  tsfresh   0.9086  (-0.0602)
time 15.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built feature-set stratified co-association voting: split the 27 columns into 5 deterministic balanced folds (round-robin, 6/6/5/5/5), ran vote_links(maps=12, size=8, passes=100) per fold, built a training co-association matrix and a train×test cross co-association matrix, assigned training rows with pam on the distance 1−C, and assigned each test row per-row by the mean cross co-association of its cluster's training rows (no test–test dependence). Local checks on 12 folds (autocorr, rqa) and three test-assignment variants all gave ~0.68–0.69 vs 0.77 for the current best. The official scorer confirms: mean 0.8127 vs best 0.8944 (−0.0817, SE 0.0075), worse on all five feature sets (rqa −0.064, autocorr −0.108, spectr −0.105, mix −0.072, tsfresh −0.060). Most likely reason: each fold sees only 5–6 of the 27 columns, so every stratified run produces a weak clustering, and averaging the co-associations of five weak views loses the joint feature structure. A control experiment (vote_links with the same 12 maps but on all 27 columns scored ~0.764 locally vs ~0.771 for 30 maps) shows the loss is the stratification, not the reduced map count; alternative "transformed similarity" choices (1−C², spectral embedding before pam) did not help either (0.675, 0.674 locally). Not rescued further — the idea is clearly worse.
