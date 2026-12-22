# Ensemble variance-based test row confidence

Train 30 maps as usual. For each test row, compute its group assignment from each of the 30 maps independently (not the averaged ensemble). Measure the entropy across these 30 assignments: H = -Σ p(g) log p(g) for the 7 groups. For test rows with H > 1.5, reassign them to the group that contains their nearest neighbor among training rows with the same group. Rows with H ≤ 1.5 keep the ensemble assignment.

Why: High-entropy test rows are genuinely ambiguous across maps; the ensemble's averaging may blur their assignment. Using 1-NN correction only for high-uncertainty rows avoids the problem that 1-NN hurts confident rows (seen in the 1-NN experiment) while helping genuinely uncertain ones.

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

## run_python Write confidence.py and test it on one fold of 'mix', compare with base on same fold

```python
code = '''import numpy as np
from itertools import permutations
from movement_lab import (train_map, links, dist, top_vectors, unit_rows,
                          kmeans, read_links, GROUPS)

_PERMS = np.array(list(permutations(range(GROUPS))))
_COLS = np.arange(GROUPS)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    ntr, nte = len(Ztr), len(Zte)
    S = np.zeros((ntr, ntr))
    Tsum = np.zeros((nte, ntr))
    As, Bs, Ls = [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        Tsum += Q[np.ix_(b, a)] / maps
        As.append(a); Bs.append(b); Ls.append(read_links(Ztr, W, 1000 * seed + i))
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tsum / np.sqrt(np.maximum(Tsum.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    # per-map assignments aligned to the ensemble labels
    A = np.zeros((maps, nte), int)
    for i in range(maps):
        cont = np.bincount(Ls[i][As[i]] * GROUPS + lab,
                           minlength=GROUPS * GROUPS).reshape(GROUPS, GROUPS)
        p = _PERMS[(cont[_PERMS, _COLS]).sum(1).argmax()]
        A[i] = p[Ls[i][Bs[i]]]
    # entropy across the 30 assignments
    H = np.zeros(nte)
    for j in range(nte):
        cnt = np.bincount(A[:, j], minlength=GROUPS) / maps
        nz = cnt[cnt > 0]
        H[j] = -(nz * np.log(nz)).sum()
    hi = np.where(H > 1.5)[0]
    if len(hi):
        nn = dist(Zte[hi], Ztr).argmin(1)
        gte[hi] = lab[nn]
    return lab, gte
'''
with open("confidence.py", "w") as f:
    f.write(code)

import time
import numpy as np
from movement_lab import load, standardize, folds, hits

X, y, child = load("mix")
names = list(dict.fromkeys(child))
fold = {names[c]: i % 9 for i, c in enumerate(child)}
f = np.array([fold[c] for c in child])
te = np.where(f == 0)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

import confidence
t0 = time.time()
gtr, gte = confidence.cluster(Ztr, Zte, 1)
dt = time.time() - t0
acc = hits(gtr, gte, y[tr], y[te])
print("time %.1fs, groups tr %d te %d, acc on this fold %.3f" %
      (dt, len(set(gtr)), len(set(gte)), acc.mean()))

# entropy distribution sanity check
import numpy as np
Ztr_c, Zte_c = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
# recompute quickly? skip; just report base accuracy on same fold for reference
from movement_lab import vote_links
t0 = time.time()
btr, bte = vote_links(Ztr_c, Zte_c, 1, maps=30, size=8, passes=100)
print("base acc same fold %.3f, time %.1fs" % (hits(btr, bte, y[tr], y[te]).mean(), time.time() - t0))
'''
)
```

```
script: scripts/step01.py
exit code: 1   time: 0.04 s
--- stdout ---

--- stderr ---
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_449/scripts/step01.py", line 81
    '''
    ^
SyntaxError: unterminated triple-quoted string literal (detected at line 82)

```

## run_python Write confidence.py and test on one fold of 'mix', compare to base on same fold

```python
code = """import numpy as np
from itertools import permutations
from movement_lab import (train_map, links, dist, top_vectors, unit_rows,
                          kmeans, read_links, GROUPS)

_PERMS = np.array(list(permutations(range(GROUPS))))
_COLS = np.arange(GROUPS)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    ntr, nte = len(Ztr), len(Zte)
    S = np.zeros((ntr, ntr))
    Tsum = np.zeros((nte, ntr))
    As, Bs, Ls = [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        Tsum += Q[np.ix_(b, a)] / maps
        As.append(a); Bs.append(b); Ls.append(read_links(Ztr, W, 1000 * seed + i))
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tsum / np.sqrt(np.maximum(Tsum.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    A = np.zeros((maps, nte), int)
    for i in range(maps):
        cont = np.bincount(Ls[i][As[i]] * GROUPS + lab,
                           minlength=GROUPS * GROUPS).reshape(GROUPS, GROUPS)
        p = _PERMS[(cont[_PERMS, _COLS]).sum(1).argmax()]
        A[i] = p[Ls[i][Bs[i]]]
    H = np.zeros(nte)
    for j in range(nte):
        cnt = np.bincount(A[:, j], minlength=GROUPS) / maps
        nz = cnt[cnt > 0]
        H[j] = -(nz * np.log(nz)).sum()
    hi = np.where(H > 1.5)[0]
    if len(hi):
        nn = dist(Zte[hi], Ztr).argmin(1)
        gte[hi] = lab[nn]
    return lab, gte
"""
with open("confidence.py", "w") as f:
    f.write(code)

import time
import numpy as np
from movement_lab import load, standardize, folds, hits, vote_links

X, y, child = load("mix")
names = list(dict.fromkeys(child))
fold = {names[c]: i % 9 for i, c in enumerate(child)}
f = np.array([fold[c] for c in child])
te = np.where(f == 0)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

import confidence
t0 = time.time()
gtr, gte = confidence.cluster(Ztr, Zte, 1)
dt = time.time() - t0
print("time %.1fs, groups tr %d te %d, acc %.3f" %
      (dt, len(set(gtr)), len(set(gte)), hits(gtr, gte, y[tr], y[te]).mean()))

Ztr_c, Zte_c = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
t0 = time.time()
btr, bte = vote_links(Ztr_c, Zte_c, 1, maps=30, size=8, passes=100)
print("base acc same fold %.3f, time %.1fs" %
      (hits(btr, bte, y[tr], y[te]).mean(), time.time() - t0))
"""
```

```
script: scripts/step02.py
exit code: 1   time: 0.04 s
--- stdout ---

--- stderr ---
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_449/scripts/step02.py", line 75
    """
    ^
SyntaxError: unterminated triple-quoted string literal (detected at line 75)

```

## run_python Write confidence.py and test on one fold of 'mix', compare to base on same fold

```python
code = """import numpy as np
from itertools import permutations
from movement_lab import (train_map, links, dist, top_vectors, unit_rows,
                          kmeans, read_links, GROUPS)

_PERMS = np.array(list(permutations(range(GROUPS))))
_COLS = np.arange(GROUPS)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    ntr, nte = len(Ztr), len(Zte)
    S = np.zeros((ntr, ntr))
    Tsum = np.zeros((nte, ntr))
    As, Bs, Ls = [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        Tsum += Q[np.ix_(b, a)] / maps
        As.append(a); Bs.append(b); Ls.append(read_links(Ztr, W, 1000 * seed + i))
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tsum / np.sqrt(np.maximum(Tsum.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    A = np.zeros((maps, nte), int)
    for i in range(maps):
        cont = np.bincount(Ls[i][As[i]] * GROUPS + lab,
                           minlength=GROUPS * GROUPS).reshape(GROUPS, GROUPS)
        p = _PERMS[(cont[_PERMS, _COLS]).sum(1).argmax()]
        A[i] = p[Ls[i][Bs[i]]]
    H = np.zeros(nte)
    for j in range(nte):
        cnt = np.bincount(A[:, j], minlength=GROUPS) / maps
        nz = cnt[cnt > 0]
        H[j] = -(nz * np.log(nz)).sum()
    hi = np.where(H > 1.5)[0]
    if len(hi):
        nn = dist(Zte[hi], Ztr).argmin(1)
        gte[hi] = lab[nn]
    return lab, gte
"""
with open("confidence.py", "w") as f:
    f.write(code)

import time
import numpy as np
from movement_lab import load, standardize, hits, vote_links

X, y, child = load("mix")
names = list(dict.fromkeys(child))
fold = {names[c]: i % 9 for i, c in enumerate(child)}
f = np.array([fold[c] for c in child])
te = np.where(f == 0)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

import confidence
t0 = time.time()
gtr, gte = confidence.cluster(Ztr, Zte, 1)
dt = time.time() - t0
print("time %.1fs, groups tr %d te %d, acc %.3f" %
      (dt, len(set(gtr)), len(set(gte)), hits(gtr, gte, y[tr], y[te]).mean()))

Ztr_c, Zte_c = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
t0 = time.time()
btr, bte = vote_links(Ztr_c, Zte_c, 1, maps=30, size=8, passes=100)
print("base acc same fold %.3f, time %.1fs" %
      (hits(btr, bte, y[tr], y[te]).mean(), time.time() - t0))
```

```
script: scripts/step03.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_449/scripts/step03.py", line 57, in <module>
    fold = {names[c]: i % 9 for i, c in enumerate(child)}
            ~~~~~^^^
TypeError: list indices must be integers or slices, not numpy.str_

```

## run_python Test confidence.py on one fold of 'mix' vs base

```python
import time
import numpy as np
from movement_lab import load, standardize, hits, vote_links

X, y, child = load("mix")
fold = {c: i % 9 for i, c in enumerate(child)}
f = np.array([fold[c] for c in child])
te = np.where(f == 0)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

import confidence
t0 = time.time()
gtr, gte = confidence.cluster(Ztr, Zte, 1)
dt = time.time() - t0
print("time %.1fs, groups tr %d te %d, acc %.3f" %
      (dt, len(set(gtr)), len(set(gte)), hits(gtr, gte, y[tr], y[te]).mean()))

Ztr_c, Zte_c = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
t0 = time.time()
btr, bte = vote_links(Ztr_c, Zte_c, 1, maps=30, size=8, passes=100)
print("base acc same fold %.3f, time %.1fs" %
      (hits(btr, bte, y[tr], y[te]).mean(), time.time() - t0))
```

```
script: scripts/step04.py
exit code: 0   time: 3.85 s
--- stdout ---
time 2.0s, groups tr 7 te 7, acc 0.938
base acc same fold 0.958, time 1.8s

```

## run_python Diagnose entropy distribution and whether 1-NN correction helps high-entropy rows

```python
import numpy as np
from movement_lab import (train_map, links, dist, top_vectors, unit_rows,
                          kmeans, read_links, hits, load, standardize)
from itertools import permutations

GROUPS = 7
PERMS = np.array(list(permutations(range(GROUPS))))
COLS = np.arange(GROUPS)

X, y, child = load("mix")
fold = {c: i % 9 for i, c in enumerate(child)}
f = np.array([fold[c] for c in child])

for fi in (0, 1, 2):
    te = np.where(f == fi)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    seed = 1
    maps, size, passes = 30, 8, 100
    ntr, nte = len(Ztr), len(Zte)
    S = np.zeros((ntr, ntr)); Tsum = np.zeros((nte, ntr))
    As, Bs, Ls = [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1); b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        Tsum += Q[np.ix_(b, a)] / maps
        As.append(a); Bs.append(b); Ls.append(read_links(Ztr, W, 1000 * seed + i))
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tsum / np.sqrt(np.maximum(Tsum.sum(1), 1e-12))[:, None] / d @ U / w)
    gte0 = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    A = np.zeros((maps, nte), int)
    for i in range(maps):
        cont = np.bincount(Ls[i][As[i]] * GROUPS + lab, minlength=49).reshape(7, 7)
        p = PERMS[(cont[PERMS, COLS]).sum(1).argmax()]
        A[i] = p[Ls[i][Bs[i]]]
    H = np.zeros(nte)
    for j in range(nte):
        cnt = np.bincount(A[:, j], minlength=GROUPS) / maps
        nz = cnt[cnt > 0]
        H[j] = -(nz * np.log(nz)).sum()
    hi = np.where(H > 1.5)[0]
    ok0 = hits(lab, gte0, y[tr], y[te])
    nn = dist(Zte[hi], Ztr).argmin(1)
    gte1 = gte0.copy(); gte1[hi] = lab[nn]
    ok1 = hits(lab, gte1, y[tr], y[te])
    print("fold %d: nte=%d, high-H rows=%d, H mean=%.2f max=%.2f | acc base=%.3f corrected=%.3f | "
          "high-H acc before=%s after=%s" %
          (fi, nte, len(hi), H.mean(), H.max(), ok0.mean(), ok1.mean(),
           (ok0[hi].mean() if len(hi) else -1), (ok1[hi].mean() if len(hi) else -1)))
```

```
script: scripts/step05.py
exit code: 0   time: 6.39 s
--- stdout ---
fold 0: nte=48, high-H rows=48, H mean=1.79 max=1.91 | acc base=0.958 corrected=0.938 | high-H acc before=0.9583333333333334 after=0.9375
fold 1: nte=48, high-H rows=48, H mean=1.74 max=1.89 | acc base=1.000 corrected=1.000 | high-H acc before=1.0 after=1.0
fold 2: nte=48, high-H rows=48, H mean=1.81 max=1.93 | acc base=1.000 corrected=0.979 | high-H acc before=1.0 after=0.9791666666666666

```

## score Ensemble variance confidence: per-map aligned assignments, entropy H, 1-NN correction for H>1.5

```python
import numpy as np
from itertools import permutations
from movement_lab import (train_map, links, dist, top_vectors, unit_rows,
                          kmeans, read_links, GROUPS)

_PERMS = np.array(list(permutations(range(GROUPS))))
_COLS = np.arange(GROUPS)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    ntr, nte = len(Ztr), len(Zte)
    S = np.zeros((ntr, ntr))
    Tsum = np.zeros((nte, ntr))
    As, Bs, Ls = [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        Tsum += Q[np.ix_(b, a)] / maps
        As.append(a); Bs.append(b); Ls.append(read_links(Ztr, W, 1000 * seed + i))
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tsum / np.sqrt(np.maximum(Tsum.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    A = np.zeros((maps, nte), int)
    for i in range(maps):
        cont = np.bincount(Ls[i][As[i]] * GROUPS + lab,
                           minlength=GROUPS * GROUPS).reshape(GROUPS, GROUPS)
        p = _PERMS[(cont[_PERMS, _COLS]).sum(1).argmax()]
        A[i] = p[Ls[i][Bs[i]]]
    H = np.zeros(nte)
    for j in range(nte):
        cnt = np.bincount(A[:, j], minlength=GROUPS) / maps
        nz = cnt[cnt > 0]
        H[j] = -(nz * np.log(nz)).sum()
    hi = np.where(H > 1.5)[0]
    if len(hi):
        nn = dist(Zte[hi], Ztr).argmin(1)
        gte[hi] = lab[nn]
    return lab, gte
```

```
mean 0.8914, best so far 0.8944 on the same seeds: -0.0030 (standard error 0.0034; children better / worse: 12 / 20)
  rqa       0.6412  (+0.0035)
  autocorr  0.8958  (-0.0104)
  spectr    0.9780  (-0.0035)
  mix       0.9769  (-0.0012)
  tsfresh   0.9653  (-0.0035)
time 28.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea: train 30 short robust maps (as in vote_links), read each map into 7 groups via spectral clustering of its links, align each map's labels to the ensemble labels by a 7!-permutation contingency match, compute per-test-row entropy H over the 30 aligned assignments, and reassign rows with H > 1.5 to the ensemble group of their nearest training row (1-NN).

Result: scorer mean 0.8914 vs best 0.8944 (-0.0030, within the 0.0034 standard error; 12 children better / 20 worse; 4 of 5 feature sets slightly down). The idea does not improve the method.

Diagnosis (measured, not guessed): the entropy is not discriminative. Across three folds of 'mix', every test row had H > 1.5 (mean H ≈ 1.74-1.81 out of a maximum of 1.95), because the 30 individual map readings rarely agree — a single map's spectral cut is far noisier than the ensemble that averages 30 co-association matrices. So the "correction for uncertain rows" degenerates into plain 1-NN on all rows, and that 1-NN hurt accuracy on every fold tested (0.938 vs 0.958, 1.000 vs 0.979, one tie). The likely reason for the failure: per-map disagreement measures map noise, not row ambiguity, so no entropy threshold separates genuinely ambiguous rows from the rest; and 1-NN on heavy-tailed, child-specific features overrides the smoother ensemble structure.
