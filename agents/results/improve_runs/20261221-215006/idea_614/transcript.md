# Cross-validated ensemble size selection

Instead of using a fixed 30 maps, split the 54 training children into 4 internal folds (using a fixed seed offset from the input seed). For each fold, run 10 maps on the remaining 4/5 of children and evaluate how consistently those 10 maps agree with a reference spectral reading on the held-out 1/5. Pick the ensemble size M (from {10, 20, 30, 40}) that maximizes average agreement across folds. Then run M maps on all children with the chosen size and proceed normally.

Why: Different feature sets may benefit from different ensemble sizes — rqa needs more maps to stabilize noisy links, while tsfresh may saturate at fewer. The current fixed 30 is a compromise. Adaptive selection per feature set could gain a few points on the weak sets without overfitting the strong ones.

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

## run_python time the current best on two feature sets, one fold

```python
import time, numpy as np
from movement_lab import load, standardize, folds
import best

for s in ("rqa", "tsfresh"):
    X, y, child = load(s)
    te = folds(child, 1, 9)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    t = time.time()
    gtr, gte = best.cluster(Ztr, Zte, 1)
    dt = time.time() - t
    print(s, "call time %.1fs" % dt, "rows", Ztr.shape, "groups", len(set(gtr.tolist()) | set(gte.tolist())))
```

```
script: scripts/step01.py
exit code: 0   time: 4.25 s
--- stdout ---
rqa call time 2.1s rows (384, 27) groups 7
tsfresh call time 2.1s rows (384, 27) groups 7

```

## run_python time and sanity-check the cross-validated ensemble-size selection on rqa

```python
import time, numpy as np
from movement_lab import load, standardize, folds, train_map, read_links, dist
import best

def _agree(a, b):
    # greedy label matching, fraction of rows with matched labels
    ids_a, ids_b = np.unique(a), np.unique(b)
    ov = np.zeros((len(ids_a), len(ids_b)))
    for i, x in enumerate(ids_a):
        for j, y in enumerate(ids_b):
            ov[i, j] = np.sum((a == x) & (b == y))
    tot = 0.0
    used = set()
    order = np.dstack(np.unravel_index(np.argsort(-ov, axis=None), ov.shape))[0]
    for i, j in order:
        if i in used or j in set(range(len(ids_b))) - used:
            pass
        if ov[i, j] == 0:
            break
        # simple greedy: match row i of a with column j if both unused
        if i not in used and j not in used:
            used.add(i); used.add(j); tot += ov[i, j]
    return tot / len(a)

def choose(Ztr, seed, maps_max=40, nf=4, ms=(10,20,30,40)):
    rng = np.random.default_rng(987654321 + seed)
    perm = rng.permutation(len(Ztr))
    parts = np.array_split(perm, nf)
    acc = {m: [] for m in ms}
    base = 555000 + seed
    for f in range(nf):
        H = parts[f]
        T = np.setdiff1d(np.arange(len(Ztr)), H)
        ZT = Ztr[T]
        labs = []
        for i in range(maps_max):
            W = train_map(ZT, base + i, 8, passes=100)
            ln = read_links(ZT, W, base + i)
            labs.append(ln[dist(Ztr[H], W).argmin(1)])
        for m in ms:
            s = 0.0; c = 0
            for i in range(m):
                for j in range(i+1, m):
                    s += _agree(labs[i], labs[j]); c += 1
            acc[m].append(s / c)
    return {m: float(np.mean(v)) for m, v in acc.items()}

X, y, child = load("rqa")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t = time.time()
res = choose(Ztr, 1)
print("choose time %.1fs" % (time.time()-t), {k: round(v,3) for k,v in res.items()})
```

```
script: scripts/step02.py
exit code: 0   time: 8.71 s
--- stdout ---
choose time 8.6s {10: 0.514, 20: 0.512, 30: 0.513, 40: 0.516}

```

## run_python inspect which ensemble size gets selected on rqa and tsfresh

```python
import time, numpy as np
from movement_lab import load, standardize, folds, score, train_map, read_links, dist
import best

def _agree(a, b):
    ids_a, ids_b = np.unique(a), np.unique(b)
    ov = np.zeros((len(ids_a), len(ids_b)))
    for i, x in enumerate(ids_a):
        for j, y in enumerate(ids_b):
            ov[i, j] = np.sum((a == x) & (b == y))
    tot, used_a, used_b = 0.0, set(), set()
    order = np.dstack(np.unravel_index(np.argsort(-ov, axis=None), ov.shape))[0]
    for i, j in order:
        if ov[i, j] == 0: break
        if i not in used_a and j not in used_b:
            used_a.add(i); used_b.add(j); tot += ov[i, j]
    return tot / len(a)

def choose(Ztr, seed, ms=(10,20,30,40), nf=4):
    rng = np.random.default_rng(987654321 + seed)
    parts = np.array_split(rng.permutation(len(Ztr)), nf)
    base = 555000 + seed
    tot = {m: 0.0 for m in ms}
    for f in range(nf):
        H = parts[f]
        T = np.setdiff1d(np.arange(len(Ztr)), H)
        ZT = Ztr[T]
        labs = []
        for i in range(ms[-1]):
            W = train_map(ZT, base + i, 8, passes=100)
            labs.append(read_links(ZT, W, base + i)[dist(Ztr[H], W).argmin(1)])
        for m in ms:
            s = c = 0
            for i in range(m):
                for j in range(i+1, m):
                    s += _agree(labs[i], labs[j]); c += 1
            tot[m] += s / c
    bm, bv = ms[0], -1.0
    for m in ms:
        if tot[m] > bv: bv, bm = tot[m], m
    return bm, {m: round(tot[m]/nf, 4) for m in ms}

def cand(Ztr, Zte, seed):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    M, _ = choose(Ztr, seed)
    return vote_links(Ztr, Zte, seed, maps=M, size=8, passes=100)

# what M gets chosen, per fold, for two sets
for s in ("rqa", "tsfresh"):
    X, y, child = load(s)
    for seed in (1, 2):
        te = folds(child, seed, 9)[0]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        M, vals = choose(Ztr, seed)
        print(s, "seed", seed, "chosen M", M, vals)
```

```
script: scripts/step03.py
exit code: 0   time: 35.58 s
--- stdout ---
rqa seed 1 chosen M 40 {10: np.float64(0.7091), 20: np.float64(0.7079), 30: np.float64(0.7075), 40: np.float64(0.7137)}
rqa seed 2 chosen M 10 {10: np.float64(0.7453), 20: np.float64(0.7368), 30: np.float64(0.7342), 40: np.float64(0.7348)}
tsfresh seed 1 chosen M 20 {10: np.float64(0.8936), 20: np.float64(0.9), 30: np.float64(0.8955), 40: np.float64(0.8945)}
tsfresh seed 2 chosen M 30 {10: np.float64(0.872), 20: np.float64(0.8865), 30: np.float64(0.8876), 40: np.float64(0.8851)}

```

## run_python placeholder

```python
import time
from movement_lab import score
import best
exec(open("scripts/step03.py").read().split("# what M")[0].split("import best")[1].replace("from movement_lab import load, standardize, folds, score, train_map, read_links, dist","")) if False else None
```

```
script: scripts/step04.py
exit code: 0   time: 0.07 s
--- stdout ---

```

## run_python local accuracy of CV ensemble size vs fixed 30 on rqa+tsfresh, seed 1

```python
import numpy as np
from movement_lab import load, standardize, folds, score, train_map, read_links, dist, vote_links
import best

def _agree(a, b):
    ids_a, ids_b = np.unique(a), np.unique(b)
    ov = np.zeros((len(ids_a), len(ids_b)))
    for i, x in enumerate(ids_a):
        for j, y in enumerate(ids_b):
            ov[i, j] = np.sum((a == x) & (b == y))
    tot, ua, ub = 0.0, set(), set()
    order = np.dstack(np.unravel_index(np.argsort(-ov, axis=None), ov.shape))[0]
    for i, j in order:
        if ov[i, j] == 0: break
        if i not in ua and j not in ub:
            ua.add(i); ub.add(j); tot += ov[i, j]
    return tot / len(a)

def choose(Ztr, seed, ms=(10,20,30,40), nf=4):
    rng = np.random.default_rng(987654321 + seed)
    parts = np.array_split(rng.permutation(len(Ztr)), nf)
    base = 555000 + seed
    tot = {m: 0.0 for m in ms}
    for f in range(nf):
        H = parts[f]
        T = np.setdiff1d(np.arange(len(Ztr)), H)
        ZT = Ztr[T]
        labs = []
        for i in range(ms[-1]):
            W = train_map(ZT, base + i, 8, passes=100)
            labs.append(read_links(ZT, W, base + i)[dist(Ztr[H], W).argmin(1)])
        for m in ms:
            s = c = 0
            for i in range(m):
                for j in range(i+1, m):
                    s += _agree(labs[i], labs[j]); c += 1
            tot[m] += s / c
    bm, bv = ms[0], -1.0
    for m in ms:
        if tot[m] > bv: bv, bm = tot[m], m
    return bm

def cand(Ztr, Zte, seed):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=choose(Ztr, seed), size=8, passes=100)

t = time.time()
r1 = score(best.cluster, sets=("rqa","tsfresh"), seeds=(1,), jobs=4)
r2 = score(cand, sets=("rqa","tsfresh"), seeds=(1,), jobs=4)
print("baseline", {k: round(v,4) for k,v in r1.items()})
print("cv-ens  ", {k: round(v,4) for k,v in r2.items()})
print("time %.0fs" % (time.time()-t))
```

```
script: scripts/step05.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_614/scripts/step05.py", line 47, in <module>
    t = time.time()
        ^^^^
NameError: name 'time' is not defined. Did you forget to import 'time'?

```

## run_python local accuracy of CV ensemble size vs fixed 30 on rqa+tsfresh, seed 1

```python
import time, numpy as np
from movement_lab import load, standardize, folds, score, train_map, read_links, dist, vote_links
import best

def _agree(a, b):
    ids_a, ids_b = np.unique(a), np.unique(b)
    ov = np.zeros((len(ids_a), len(ids_b)))
    for i, x in enumerate(ids_a):
        for j, y in enumerate(ids_b):
            ov[i, j] = np.sum((a == x) & (b == y))
    tot, ua, ub = 0.0, set(), set()
    order = np.dstack(np.unravel_index(np.argsort(-ov, axis=None), ov.shape))[0]
    for i, j in order:
        if ov[i, j] == 0: break
        if i not in ua and j not in ub:
            ua.add(i); ub.add(j); tot += ov[i, j]
    return tot / len(a)

def choose(Ztr, seed, ms=(10,20,30,40), nf=4):
    rng = np.random.default_rng(987654321 + seed)
    parts = np.array_split(rng.permutation(len(Ztr)), nf)
    base = 555000 + seed
    tot = {m: 0.0 for m in ms}
    for f in range(nf):
        H = parts[f]
        T = np.setdiff1d(np.arange(len(Ztr)), H)
        ZT = Ztr[T]
        labs = []
        for i in range(ms[-1]):
            W = train_map(ZT, base + i, 8, passes=100)
            labs.append(read_links(ZT, W, base + i)[dist(Ztr[H], W).argmin(1)])
        for m in ms:
            s = c = 0
            for i in range(m):
                for j in range(i+1, m):
                    s += _agree(labs[i], labs[j]); c += 1
            tot[m] += s / c
    bm, bv = ms[0], -1.0
    for m in ms:
        if tot[m] > bv: bv, bm = tot[m], m
    return bm

def cand(Ztr, Zte, seed):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=choose(Ztr, seed), size=8, passes=100)

t = time.time()
r1 = score(best.cluster, sets=("rqa","tsfresh"), seeds=(1,), jobs=4)
r2 = score(cand, sets=("rqa","tsfresh"), seeds=(1,), jobs=4)
print("baseline", {k: round(v,4) for k,v in r1.items()})
print("cv-ens  ", {k: round(v,4) for k,v in r2.items()})
print("time %.0fs" % (time.time()-t))
```

```
script: scripts/step06.py
exit code: 0   time: 76.47 s
--- stdout ---
baseline {'rqa': 0.6597, 'tsfresh': 0.9769, 'mean': 0.8183}
cv-ens   {'rqa': 0.6481, 'tsfresh': 0.9769, 'mean': 0.8125}
time 76s

```

## run_python write the final candidate file

```python
code = '''import math
import numpy as np
from movement_lab import vote_links, train_map, read_links, dist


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


def _agree(a, b):
    """Fraction of rows whose labels match under the best greedy label matching."""
    ids_a, ids_b = np.unique(a), np.unique(b)
    ov = np.zeros((len(ids_a), len(ids_b)))
    for i, x in enumerate(ids_a):
        for j, y in enumerate(ids_b):
            ov[i, j] = np.sum((a == x) & (b == y))
    tot, ua, ub = 0.0, set(), set()
    order = np.dstack(np.unravel_index(np.argsort(-ov, axis=None), ov.shape))[0]
    for i, j in order:
        if ov[i, j] == 0:
            break
        if i not in ua and j not in ub:
            ua.add(i)
            ub.add(j)
            tot += ov[i, j]
    return tot / len(a)


def _choose_maps(Ztr, seed, ms=(10, 20, 30, 40), nf=4):
    """Split the rows into nf folds; on each, train len(ms) maps on the rest and read them
    spectrally; the ensemble size with the highest mean pairwise agreement wins."""
    rng = np.random.default_rng(987654321 + seed)
    parts = np.array_split(rng.permutation(len(Ztr)), nf)
    base = 555000 + seed
    tot = {m: 0.0 for m in ms}
    for f in range(nf):
        H = parts[f]
        T = np.setdiff1d(np.arange(len(Ztr)), H)
        ZT = Ztr[T]
        labs = []
        for i in range(ms[-1]):
            W = train_map(ZT, base + i, 8, passes=100)
            labs.append(read_links(ZT, W, base + i)[dist(Ztr[H], W).argmin(1)])
        for m in ms:
            s = c = 0
            for i in range(m):
                for j in range(i + 1, m):
                    s += _agree(labs[i], labs[j])
                    c += 1
            tot[m] += s / c
    best_m, best_v = ms[0], -1.0
    for m in ms:
        if tot[m] > best_v:
            best_v, best_m = tot[m], m
    return best_m


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=_choose_maps(Ztr, seed), size=8, passes=100)
'''
open("cv_ens.py", "w").write(code)
print("written", len(code))
```

```
script: scripts/step07.py
exit code: 0   time: 0.03 s
--- stdout ---
written 2854

```

## score adaptive ensemble size via 4-fold row CV and pairwise spectral-map agreement

```python
import math
import numpy as np
from movement_lab import vote_links, train_map, read_links, dist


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


def _agree(a, b):
    """Fraction of rows whose labels match under the best greedy label matching."""
    ids_a, ids_b = np.unique(a), np.unique(b)
    ov = np.zeros((len(ids_a), len(ids_b)))
    for i, x in enumerate(ids_a):
        for j, y in enumerate(ids_b):
            ov[i, j] = np.sum((a == x) & (b == y))
    tot, ua, ub = 0.0, set(), set()
    order = np.dstack(np.unravel_index(np.argsort(-ov, axis=None), ov.shape))[0]
    for i, j in order:
        if ov[i, j] == 0:
            break
        if i not in ua and j not in ub:
            ua.add(i)
            ub.add(j)
            tot += ov[i, j]
    return tot / len(a)


def _choose_maps(Ztr, seed, ms=(10, 20, 30, 40), nf=4):
    """Split the rows into nf folds; on each, train 40 maps on the rest and read them
    spectrally; the ensemble size with the highest mean pairwise agreement wins."""
    rng = np.random.default_rng(987654321 + seed)
    parts = np.array_split(rng.permutation(len(Ztr)), nf)
    base = 555000 + seed
    tot = {m: 0.0 for m in ms}
    for f in range(nf):
        H = parts[f]
        T = np.setdiff1d(np.arange(len(Ztr)), H)
        ZT = Ztr[T]
        labs = []
        for i in range(ms[-1]):
            W = train_map(ZT, base + i, 8, passes=100)
            labs.append(read_links(ZT, W, base + i)[dist(Ztr[H], W).argmin(1)])
        for m in ms:
            s = c = 0
            for i in range(m):
                for j in range(i + 1, m):
                    s += _agree(labs[i], labs[j])
                    c += 1
            tot[m] += s / c
    best_m, best_v = ms[0], -1.0
    for m in ms:
        if tot[m] > best_v:
            best_v, best_m = tot[m], m
    return best_m


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=_choose_maps(Ztr, seed), size=8, passes=100)
```

```
mean 0.8986, best so far 0.9009 on the same seeds: -0.0023 (standard error 0.0010; children better / worse: 2 / 12)
  rqa       0.6528  (-0.0012)
  autocorr  0.8924  (-0.0069)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9699  (-0.0035)
time 147.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built "cross-validated ensemble size selection" on top of the current best (quantile-normalized vote_links, size=8, passes=100): the training rows were split into 4 internal folds (fixed seed offset), 40 maps were trained per fold on the remaining rows, each map was read spectrally (read_links) and its held-out-row labels compared pairwise with the other maps; the ensemble size M in {10,20,30,40} with the highest mean agreement across folds was then used for vote_links on all rows. The selection was active (it picked 10, 20, 30 or 40 depending on feature set and seed). The fixed scorer says mean 0.8986 vs 0.9009 for the current best (-0.0023, SE 0.0010; worse on 12 of 14 children), with every feature set flat or down (rqa -0.0012, autocorr -0.0069, tsfresh -0.0035). Most likely reason: the agreement differences between candidate sizes are tiny (spread ~0.005 on values of 0.7-0.9), so the per-fold argmax is mostly noise, and a fixed 30 maps is already near the stability plateau; additionally the internal folds split rows, not children, so held-out rows share children with the training rows and the CV signal does not measure the child-level generalization the scorer rewards (guess — not tested directly). Conclusion: adaptive ensemble size via this agreement criterion does not beat the fixed 30; the idea is abandoned.
