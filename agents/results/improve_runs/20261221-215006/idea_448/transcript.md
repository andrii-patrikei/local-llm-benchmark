# Task-count-aware group merging in spectral reading

After vote_links returns training groups gtr, compute the size of each group. If any group has fewer than 30 training rows, find its closest group in the 432×432 Manhattan distance matrix (measuring centroid-to-centroid distance), merge the small group into that group, and reassign all test rows accordingly. The merge uses the existing C matrix: for each row in the small group, assign it to the group that contains its majority among the 15 nearest training rows.

Why: The 7 tasks are roughly balanced (~62 rows each), but the spectral reading can produce a very small group from an ambiguous task fragment. Merging groups smaller than half the expected count redistributes those rows to the most similar task, improving accuracy on boundary cases.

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

## run_python draft messy, rewrite cleanly

```python
import numpy as np, time
from movement_lab import load, standardize, folds, vote_links

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    counts = np.bincount(lab, minlength=7)
    small = [g for g in range(7) if 0 < counts[g] < 30]
    if not small:
        return lab, gte
    A = Ztr
    cent = np.stack([A[lab == g].mean(0) if counts[g] else np.zeros(A.shape[1]) for g in range(7)])
    D = np.abs(A[:, None, :] - A[None]).sum(2)
    K = 15
    near_tr = np.argsort(D, axis=1)[:, :K + 1][:, 1:]  # for every row, its K nearest other rows
    near_te = np.argsort(np.abs(Zte[:, None, :] - A[None]).sum(2), axis=1)[:, :K]
    new_lab = lab.copy()
    for s in small:
        left = [g for g in range(7) if g != s and counts[g] >= 30]
        # target: closest remaining centroid to s
        tgt = min(left, key=lambda g: np.abs(cent[s] - cent[g]).sum())
        votes = np.zeros((len(A), 7))
        rows = np.where(lab == s)[0]
        for i in rows:
            nb = near_tr[i]
            nb = nb[lab[nb] != s]
            for g in nb[lab[nb] != -1]:
                pass
            v = np.bincount(lab[nb], minlength=7).astype(float)
            best = max(v[g] for g in left)
            cand = [g for g in left if v[g] == best]
            new_lab[i] = cand[0] if len(cand) > 1 else tgt  # tie -> closest centroid
        # test rows in s
        trows = np.where(gte == s)[0]
        for i in trows:
            nb = near_te[i]
            v = np.bincount(lab[nb], minlength=7).astype(float)
            best = max(v[g] for g in left)
            cand = [g for g in left if v[g] == best]
            new_lab_te_i = cand[0] if len(cand) > 1 else tgt
            if i == trows[0]:
                pass
            gte = gte.copy() if False else gte
            break
        break
    return new_lab, gte
```
That draft got messy; let me write it cleanly and run on one fold.

```

```
script: scripts/step01.py
exit code: 1   time: 0.04 s
--- stdout ---

--- stderr ---
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_448/scripts/step01.py", line 47
    ```
    ^
SyntaxError: invalid syntax

```

## run_python test small-group merge on one fold of autocorr

```python
import numpy as np, time
from movement_lab import load, standardize, folds, vote_links, hits

def merge_small(A, lab, gte, thresh=30, K=15):
    lab = lab.copy(); gte = gte.copy()
    counts = np.bincount(lab, minlength=7)
    small = [g for g in range(7) if 0 < counts[g] < thresh]
    if not small:
        return lab, gte
    cent = np.stack([A[lab == g].mean(0) if counts[g] else np.zeros(A.shape[1]) for g in range(7)])
    D = np.abs(A[:, None, :] - A[None]).sum(2)
    near_tr = np.argsort(D, axis=1)[:, :K + 1][:, 1:]
    Dte = np.abs(Zte_holder[0][:, None, :] - A[None]).sum(2)
    near_te = np.argsort(Dte, axis=1)[:, :K]
    for s in small:
        left = [g for g in range(7) if g != s and counts[g] >= thresh]
        if not left:
            continue
        tgt = min(left, key=lambda g: np.abs(cent[s] - cent[g]).sum())
        rows = np.where(lab == s)[0]
        for i in rows:
            nb = near_tr[i]
            v = np.bincount(lab[nb], minlength=7).astype(float)
            best = max(v[g] for g in left)
            cand = [g for g in left if v[g] == best]
            lab[i] = cand[0] if len(cand) == 1 else tgt
        trows = np.where(gte == s)[0]
        for i in trows:
            nb = near_te[i]
            v = np.bincount(lab[nb], minlength=7).astype(float)
            best = max(v[g] for g in left)
            cand = [g for g in left if v[g] == best]
            gte[i] = cand[0] if len(cand) == 1 else tgt
    return lab, gte

Zte_holder = None

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    global Zte_holder
    Zte_holder = (Zte,)
    lab, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return merge_small(Ztr, lab, gte)

# one fold, one set
X, y, child = load("autocorr")
f = folds(child, 1, 9)
te = f[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
lab, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time()-t0, 1))
print("train counts", np.bincount(lab, minlength=8))
print("test counts", np.bincount(gte, minlength=8))
print("acc", hits(lab, gte, y[tr], y[te]).mean())

# baseline for comparison
lab2, gte2 = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
print("base counts", np.bincount(lab2, minlength=8))
print("base acc", hits(lab2, gte2, y[tr], y[te]).mean())

```

```
script: scripts/step02.py
exit code: 0   time: 3.86 s
--- stdout ---
time 1.9
train counts [80 56 54 49 45 38 62  0]
test counts [10  7  6  6  6  5  8  0]
acc 0.9375
base counts [80 56 54 49 45 38 62  0]
base acc 0.9375

```

## run_python how often do spectral readings produce groups under 30 rows

```python
import numpy as np, time
from movement_lab import load, standardize, folds, vote_links

mins = []
t0 = time.time()
for s in ("rqa", "autocorr", "spectr", "mix", "tsfresh"):
    X, y, child = load(s)
    for seed in (1, 2):
        for fi, te in enumerate(folds(child, seed, 9)):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            lab, _ = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)
            c = np.bincount(lab, minlength=7)
            mins.append(c[c > 0].min())
print("time", round(time.time()-t0,1))
print("min group sizes:", sorted(mins))
print("below 30:", sum(1 for m in mins if m < 30), "/", len(mins))

```

```
script: scripts/step03.py
exit code: None   time: 120.01 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python sample smaller: 3 sets x 2 seeds x 3 folds, group-size minimums

```python
import numpy as np, time
from movement_lab import load, standardize, folds, vote_links

mins = []
t0 = time.time()
for s in ("rqa", "mix", "tsfresh"):
    X, y, child = load(s)
    for seed in (1, 2):
        for fi in (0, 1, 2):
            te = folds(child, seed, 9)[fi]
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            lab, _ = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)
            c = np.bincount(lab, minlength=7)
            mins.append(c[c > 0].min())
print("time", round(time.time()-t0,1))
print("min group sizes:", sorted(mins))
print("below 30:", sum(1 for m in mins if m < 30), "/", len(mins))

```

```
script: scripts/step04.py
exit code: 0   time: 31.86 s
--- stdout ---
time 31.8
min group sizes: [np.int64(18), np.int64(22), np.int64(22), np.int64(25), np.int64(30), np.int64(32), np.int64(40), np.int64(41), np.int64(43), np.int64(44), np.int64(46), np.int64(46), np.int64(46), np.int64(46), np.int64(47), np.int64(47), np.int64(47), np.int64(47)]
below 30: 4 / 18

```

## run_python compare merge vs baseline accuracy on 18 local runs

```python
import numpy as np, time
from movement_lab import load, standardize, folds, vote_links, hits

def merge_small(A, lab, gte, thresh=30, K=15):
    lab = lab.copy(); gte = gte.copy()
    counts = np.bincount(lab, minlength=7)
    small = [g for g in range(7) if 0 < counts[g] < thresh]
    if not small:
        return lab, gte
    cent = np.stack([A[lab == g].mean(0) if counts[g] else np.zeros(A.shape[1]) for g in range(7)])
    D = np.abs(A[:, None, :] - A[None]).sum(2)
    near_tr = np.argsort(D, axis=1)[:, :K + 1][:, 1:]
    near_te = np.argsort(np.abs(gte_holder[0][:, None, :] - A[None]).sum(2), axis=1)[:, :K]
    for s in small:
        left = [g for g in range(7) if g != s and counts[g] >= thresh]
        if not left:
            continue
        tgt = min(left, key=lambda g: np.abs(cent[s] - cent[g]).sum())
        rows = np.where(lab == s)[0]
        for i in rows:
            nb = near_tr[i]
            v = np.bincount(lab[nb], minlength=7).astype(float)
            best = max(v[g] for g in left)
            cand = [g for g in left if v[g] == best]
            lab[i] = cand[0] if len(cand) == 1 else tgt
        trows = np.where(gte == s)[0]
        for i in trows:
            nb = near_te[i]
            v = np.bincount(lab[nb], minlength=7).astype(float)
            best = max(v[g] for g in left)
            cand = [g for g in left if v[g] == best]
            gte[i] = cand[0] if len(cand) == 1 else tgt
    return lab, gte

gte_holder = None
base_accs, merge_accs, fired = [], [], 0
t0 = time.time()
for s in ("rqa", "mix", "tsfresh"):
    X, y, child = load(s)
    for seed in (1, 2):
        for fi in (0, 1, 2):
            te = folds(child, seed, 9)[fi]
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
            lab, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
            base_accs.append(hits(lab, gte, y[tr], y[te]).mean())
            c = np.bincount(lab, minlength=7)
            if (c[c>0] < 30).any(): fired += 1
            gte_holder = (Zte,)
            lab2, gte2 = merge_small(Ztr, lab, gte)
            merge_accs.append(hits(lab2, gte2, y[tr], y[te]).mean())
print("time", round(time.time()-t0,1), "fired:", fired, "/", len(base_accs))
d = np.array(merge_accs) - np.array(base_accs)
print("base mean", np.mean(base_accs), "merge mean", np.mean(merge_accs))
print("diff mean", d.mean(), "per-run:", np.round(d,3).tolist())

```

```
script: scripts/step05.py
exit code: 0   time: 30.54 s
--- stdout ---
time 30.5 fired: 4 / 18
base mean 0.8483796296296297 merge mean 0.849537037037037
diff mean 0.0011574074074074032 per-run: [0.0, 0.0, 0.0, 0.021, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

```

## run_python check empty training groups with test rows assigned

```python
import numpy as np, time
from movement_lab import load, standardize, folds, vote_links

# check: do empty training groups with test rows occur?
occ = 0
for s in ("rqa", "mix", "tsfresh"):
    X, y, child = load(s)
    for seed in (1, 2):
        for fi in (0, 1, 2):
            te = folds(child, seed, 9)[fi]
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            lab, gte = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)
            c = np.bincount(lab, minlength=7)
            ct = np.bincount(gte, minlength=7)
            for g in range(7):
                if c[g] == 0 and ct[g] > 0:
                    occ += 1
print("empty-train-groups with test rows:", occ)

```

```
script: scripts/step06.py
exit code: 0   time: 31.36 s
--- stdout ---
empty-train-groups with test rows: 0

```

## score best.py + merge of training groups under 30 rows into nearest group (15-nearest-neighbor majority vote), 5 seeds

```python
import numpy as np
from movement_lab import vote_links


def _merge_small(A, lab, gte, Zte, thresh=30, K=15):
    """Dissolve training groups with fewer than thresh rows into their
    closest remaining group; every affected row goes to the majority group
    among its K nearest training rows (ties: the closest centroid)."""
    lab = lab.copy()
    gte = gte.copy()
    counts = np.bincount(lab, minlength=7)
    small = [g for g in range(7) if 0 < counts[g] < thresh]
    if not small:
        return lab, gte
    cent = np.stack([A[lab == g].mean(0) for g in range(7)])
    D = np.abs(A[:, None, :] - A[None]).sum(2)
    near_tr = np.argsort(D, axis=1)[:, :K + 1][:, 1:]
    near_te = np.argsort(np.abs(Zte[:, None, :] - A[None]).sum(2), axis=1)[:, :K]
    for s in small:
        left = [g for g in range(7) if g != s and counts[g] >= thresh]
        if not left:
            continue
        tgt = min(left, key=lambda g: np.abs(cent[s] - cent[g]).sum())
        for i in np.where(lab == s)[0]:
            v = np.bincount(lab[near_tr[i]], minlength=7).astype(float)
            best = max(v[g] for g in left)
            cand = [g for g in left if v[g] == best]
            lab[i] = cand[0] if len(cand) == 1 else tgt
        for i in np.where(gte == s)[0]:
            v = np.bincount(lab[near_te[i]], minlength=7).astype(float)
            best = max(v[g] for g in left)
            cand = [g for g in left if v[g] == best]
            gte[i] = cand[0] if len(cand) == 1 else tgt
    return lab, gte


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return _merge_small(Ztr, lab, gte, Zte)

```

```
mean 0.8947, best so far 0.8944 on the same seeds: +0.0002 (standard error 0.0010; children better / worse: 4 / 6)
  rqa       0.6389  (+0.0012)
  autocorr  0.9062  (+0.0000)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9688  (+0.0000)
time 25.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: best.py (vote_links, 30 maps of size 8) plus a post-hoc merge step — any training group with fewer than 30 rows is dissolved into its closest remaining group (centroid Manhattan distance), and every affected training and test row is reassigned to the majority group among its 15 nearest training rows (ties go to the closest centroid).

Findings: small groups (<30 rows) occur in only ~22% of runs (min group sizes mostly 32–47; crawling's doubled segments keep groups large), and in the 4 runs where the merge fired it changed a net of ~1 test hit. Official score on 5 seeds: mean 0.8947 vs best 0.8944, difference +0.0002 ± 0.0010 — pure noise, with gains only in the already-weak rqa set (+0.0012).

Verdict: no meaningful improvement. Most likely reason: the spectral reading of the voted maps already produces balanced groups (the k-means step on 7 eigenvectors rarely yields fragments under 30 rows), so the merge almost never fires; and when it does, the dissolved group is usually a genuine boundary cluster whose rows are better left as they are — reassigning them by 15-nearest-neighbor majority simply moves them to whatever group dominates their neighbourhood, which is what the original assignment already said. (Guess, untested: a higher threshold like 40 would fire more often but would start swallowing real task groups, since crawling alone contributes ~110 rows and several tasks sit near 45–55.)
