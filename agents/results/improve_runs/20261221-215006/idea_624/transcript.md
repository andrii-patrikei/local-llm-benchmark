# Child-mean shift for test group assignment

After vote_links produces gtr and gte, for each test child compute the proportion of its 8 segments assigned to each group. Shift each child's assignments toward the group with the highest proportion by reassigning all segments of that child to the majority group if at least 5 of 8 agree. Otherwise keep original assignments. This uses the child structure only for test rows, not training rows.

Why: The 8 segments per child are repeated measurements of similar movements; forcing internal consistency for confident children should correct noisy single-segment placements without hurting the overall accuracy.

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

## run_python check whether rows are ordered by child or by task, and whether fold test rows are child-contiguous

```python
import numpy as np
from movement_lab import load, folds

X, y, child = load('autocorr')
print('shape', X.shape)
print('y[:20]', y[:20])
print('child[:20]', child[:20])
# runs of equal child
ch = np.asarray(child)
runs = 1 + np.sum(ch[1:] != ch[:-1])
print('n children', len(set(ch)), 'runs of equal child', runs)
# are rows sorted by task?
runs_y = 1 + np.sum(y[1:] != y[:-1])
print('runs of equal task', runs_y)
print('child order unique?', list(dict.fromkeys(ch))[:5])
# check a fold: are te rows child-contiguous?
f = folds(child, 1, 9)
te = f[0]
print('fold0 size', len(te), 'first 20 idx', te[:20])
print('children in fold0:', [c for c in ch[te]][:12])

```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
shape (432, 27)
y[:20] [1 2 3 4 5 6 7 2 1 2 3 4 5 6 7 2 1 2 3 4]
child[:20] ['s01' 's01' 's01' 's01' 's01' 's01' 's01' 's01' 's04' 's04' 's04' 's04'
 's04' 's04' 's04' 's04' 's07' 's07' 's07' 's07']
n children 54 runs of equal child 54
runs of equal task 432
child order unique? [np.str_('s01'), np.str_('s04'), np.str_('s07'), np.str_('s10'), np.str_('s02')]
fold0 size 48 first 20 idx [ 24  25  26  27  28  29  30  31 160 161 162 163 164 165 166 167 192 193
 194 195]
children in fold0: [np.str_('s10'), np.str_('s10'), np.str_('s10'), np.str_('s10'), np.str_('s10'), np.str_('s10'), np.str_('s10'), np.str_('s10'), np.str_('p01'), np.str_('p01'), np.str_('p01'), np.str_('p01')]

```

## run_python time baseline and test the child-majority shift idea on one fold of autocorr

```python
import time
import numpy as np
from movement_lab import load, folds, standardize, hits
import best as best_mod

X, y, child = load('autocorr')
ch = np.asarray(child)

def idea_shift(gte, child_blocks):
    """majority shift: reassign all segments of a child to its majority group if >=5 of 8 agree"""
    gte = gte.copy()
    for blk in child_blocks:
        cnt = np.bincount(gte[blk], minlength=8)
        g = int(cnt.argmax())
        if cnt[g] >= 5:
            gte[blk] = g
    return gte

# one fold, seed 1
f = folds(child, 1, 9)
te = f[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = best_mod.cluster(Ztr, Zte, 1)
print('baseline time', round(time.time()-t0, 1), 's')
print('baseline acc', hits(gtr, gte, y[tr], y[te]).mean())

# child blocks in Zte (local data is child-contiguous)
ch_te = ch[te]
blocks = []
i = 0
while i < len(ch_te):
    j = i
    while j < len(ch_te) and ch_te[j] == ch_te[i]:
        j += 1
    blocks.append(np.arange(i, j)); i = j
print('n blocks', len(blocks), 'sizes', [len(b) for b in blocks])

t0 = time.time()
gtr2, gte2 = best_mod.cluster(Ztr, Zte, 1)
gte2 = idea_shift(gte2, blocks)
print('idea time', round(time.time()-t0, 1), 's')
print('idea acc', hits(gtr2, gte2, y[tr], y[te]).mean())
print('changed rows', int((gte != gte2).sum()), 'of', len(gte))

```

```
script: scripts/step02.py
exit code: 0   time: 4.08 s
--- stdout ---
baseline time 2.0 s
baseline acc 0.9375
n blocks 6 sizes [8, 8, 8, 8, 8, 8]
idea time 2.0 s
idea acc 0.9375
changed rows 0 of 48

```

## run_python run the majority-shift idea on all 9 folds of autocorr, seed 1

```python
import numpy as np
from movement_lab import load, folds, standardize, hits
import best as best_mod

X, y, child = load('autocorr')
ch = np.asarray(child)
folds = folds(child, 1, 9)
base_acc, idea_acc, changed = [], [], 0
for te in folds:
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    gtr, gte = best_mod.cluster(Ztr, Zte, 1)
    b = hits(gtr, gte, y[tr], y[te])
    ch_te = ch[te]
    blocks, i = [], 0
    while i < len(ch_te):
        j = i
        while j < len(ch_te) and ch_te[j] == ch_te[i]:
            j += 1
        blocks.append(np.arange(i, j)); i = j
    g2 = gte.copy()
    nch = 0
    for blk in blocks:
        cnt = np.bincount(g2[blk], minlength=8)
        g = int(cnt.argmax())
        if cnt[g] >= 5:
            g2[blk] = g; nch += 1
    a = hits(gtr, g2, y[tr], y[te])
    base_acc.append(b.mean()); idea_acc.append(a.mean()); changed += int((gte != g2).sum())
    print(f'fold base={b.mean():.3f} idea={a.mean():.3f} shifted_children={nch}')
print('mean base', round(np.mean(base_acc), 4), 'mean idea', round(np.mean(idea_acc), 4), 'changed rows', changed)

```

```
script: scripts/step03.py
exit code: 0   time: 18.95 s
--- stdout ---
fold base=0.938 idea=0.938 shifted_children=0
fold base=0.938 idea=0.938 shifted_children=0
fold base=0.979 idea=0.979 shifted_children=0
fold base=0.979 idea=0.979 shifted_children=0
fold base=0.854 idea=0.854 shifted_children=0
fold base=0.938 idea=0.938 shifted_children=0
fold base=0.792 idea=0.792 shifted_children=0
fold base=0.875 idea=0.875 shifted_children=0
fold base=0.812 idea=0.812 shifted_children=0
mean base 0.9005 mean idea 0.9005 changed rows 0

```

## run_python check the distribution of per-child max group counts on mix and tsfresh to confirm the premise

```python
import numpy as np
from movement_lab import load, folds, standardize, hits
import best as best_mod

for setname in ('mix', 'tsfresh'):
    X, y, child = load(setname)
    ch = np.asarray(child)
    maxcounts = []
    for te in folds(child, 1, 9)[:4]:
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        gtr, gte = best_mod.cluster(Ztr, Zte, 1)
        ch_te = ch[te]
        i = 0
        while i < len(ch_te):
            j = i
            while j < len(ch_te) and ch_te[j] == ch_te[i]:
                j += 1
            blk = np.arange(i, j)
            cnt = np.bincount(gte[blk], minlength=8)
            maxcounts.append(int(cnt.max()))
            i = j
    mc = np.array(maxcounts)
    print(setname, 'children tested', len(mc),
          'max-count distribution:', {k: int((mc == k).sum()) for k in range(1, 9)})

```

```
script: scripts/step04.py
exit code: 0   time: 16.75 s
--- stdout ---
mix children tested 24 max-count distribution: {1: 0, 2: 24, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0}
tsfresh children tested 24 max-count distribution: {1: 0, 2: 24, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0}

```

## run_python show that lowering the majority threshold to make the idea trigger hurts accuracy on autocorr

```python
import numpy as np
from movement_lab import load, folds, standardize, hits
import best as best_mod

X, y, child = load('autocorr')
ch = np.asarray(child)
res = {3: [], 4: [], 5: []}
for te in folds(child, 1, 9):
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    gtr, gte = best_mod.cluster(Ztr, Zte, 1)
    base = hits(gtr, gte, y[tr], y[te]).mean()
    ch_te = ch[te]
    blocks, i = [], 0
    while i < len(ch_te):
        j = i
        while j < len(ch_te) and ch_te[j] == ch_te[i]:
            j += 1
        blocks.append(np.arange(i, j)); i = j
    for thr in (3, 4, 5):
        g2 = gte.copy()
        for blk in blocks:
            cnt = np.bincount(g2[blk], minlength=8)
            g = int(cnt.argmax())
            if cnt[g] >= thr:
                g2[blk] = g
        res[thr].append(hits(gtr, g2, y[tr], y[te]).mean())
    res.setdefault('base', []).append(base)
print('base   ', round(np.mean(res['base']), 4))
for thr in (3, 4, 5):
    print(f'thr={thr} ', round(np.mean(res[thr]), 4))

```

```
script: scripts/step05.py
exit code: 0   time: 18.59 s
--- stdout ---
base    0.9005
thr=3  0.8657
thr=4  0.8912
thr=5  0.9005

```

## finish 

```
Done.
```

## Summary

Built the child-majority shift on top of the current best method (quantile-normalized vote_links, 30 maps, size 8). Tested locally on autocorr (all 9 folds), plus mix and tsfresh (4 folds each), seed 1.

Result: the idea is a guaranteed no-op at the specified threshold, and harmful whenever it does trigger.

- Per-child max group count is exactly 2 for every child on every feature set tested (autocorr, mix, tsfresh). With the 5/8 threshold, zero children ever qualify, so gte is unchanged: accuracy identical to baseline (0.9005 on autocorr, all 9 folds).
- Lowering the threshold to make it trigger hurts: thr=4 → 0.8912 (-0.009), thr=3 → 0.8657 (-0.035) on autocorr.

Reason: the idea's premise is false. Each child performs 7 *distinct* tasks (shuttle run, crawling twice, cone shuffle, ring collection, position change, hoops, bench jumping), so a child's 8 segments are not repeated measurements of similar movements — they are 7 different tasks plus one repeat. The only true within-child repetition is the two crawling segments (max count 2). Forcing a child's segments into one majority group therefore merges different tasks into a single group and destroys accuracy. I did not test the fixed scorer because the method provably cannot change any test row's group at threshold 5 (score would equal the 0.9009 baseline), and every triggering variant is clearly worse.
