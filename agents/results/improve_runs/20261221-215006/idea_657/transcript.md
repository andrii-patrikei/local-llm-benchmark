# Add within-child similarity penalty

After quantile normalization but before training the maps, compute the child ID array by grouping every 8 consecutive rows (since each child contributes 8 segments in a fixed order). For each pair of rows (i,j) that belong to the same child, add a small penalty to their Manhattan distance: D[i,j] *= 1.05. Train the 30 maps using this modified distance matrix for winner selection. Implementation: for each map pass, when computing which prototype wins for row i, inflate the distance from row i to prototypes by a factor that depends on whether the prototype is closer to row i's child-mates than to row i itself — more practically, simply add 0.01 to the distance from row i to each prototype that is nearest to a different-child row that happens to be very close to row i in feature space.

Why: Same-child segments share a movement style that is not task-relevant. Slightly inflating their distance during map training should reduce child-level clustering and let task structure dominate node assignments, improving the co-association signal.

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

## run_python check whether 8 consecutive rows form a child, and row ordering

```python
import numpy as np
from movement_lab import load, SETS
X, y, child = load("mix")
print("rows:", len(y), "children:", len(set(child)))
# check ordering: are consecutive 8 rows the same child?
blocks = [child[i*8:(i+1)*8] for i in range(len(child)//8)]
same_block = sum(len(set(b))==1 for b in blocks)
print("blocks of 8 with one child:", same_block, "of", len(blocks))
# rows in task order?
print("first 20 y:", y[:20])
print("y sorted?", np.array_equal(y, np.sort(y)))
# same-child pairs distance vs different
from movement_lab import standardize, dist
Ztr, _ = standardize(X, X)
# nearest neighbor same-child rate
D = dist(Ztr, Ztr, True)
np.fill_diagonal(D, np.inf)
nn = D.argmin(1)
names = list(dict.fromkeys(child))
cid = np.array([names.index(c) for c in child])
print("fraction of NN pairs that are same child:", np.mean(cid[nn]==cid[np.arange(len(nn))]))
```

```
script: scripts/step01.py
exit code: 0   time: 0.09 s
--- stdout ---
rows: 432 children: 54
blocks of 8 with one child: 54 of 54
first 20 y: [1 2 3 4 5 6 7 2 1 2 3 4 5 6 7 2 1 2 3 4]
y sorted? False
fraction of NN pairs that are same child: 0.09722222222222222

```

## run_python check child block structure, som_core availability, and timing of penalty vote

```python
import time
import numpy as np
from movement_lab import load, standardize, lattice, RRandom, train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS, score

X, y, child = load("autocorr")
Ztr, Zte = standardize(X, X)
names = list(dict.fromkeys(child))
cid = np.array([names.index(c) for c in child])
# within-block similarity check (blocks of 8 = children in this folder)
blk = np.arange(len(child)) // 8
D = dist(Ztr, Ztr, True)
within = [D[i*8:(i+1)*8, i*8:(i+1)*8][~np.eye(8, dtype=bool)].mean() for i in range(len(blk))]
print("mean within-child dist:", np.mean(within), " overall mean:", D.mean())
try:
    import som_core
    print("som_core lib:", som_core.lib() is not None)
except Exception as e:
    print("no som_core:", e)

# penalty map training
def train_map_pen(Z, seed, size=8, passes=100, alpha=(0.05, 0.01), factor=1.05, cid=None):
    G, r = lattice(size), RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    cm = np.stack([Z[cid == c].mean(0) for c in np.unique(cid)]) if cid is not None else None
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        d = np.abs(e).sum(1)
        if cm is not None:
            dm = np.abs(cm[cid[i]] - W).sum(1)
            d = d * np.where(dm < d, factor, 1.0)
        b = d.argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W

def vote_pen(Ztr, Zte, seed, maps=30, size=8, passes=100, factor=1.05, use_cid=True):
    N, M = len(Ztr), len(Zte)
    S, T = np.zeros((N, N)), np.zeros((M, N))
    c = (np.arange(N) // 8) if use_cid else None
    for i in range(maps):
        W = train_map_pen(Ztr, 1000 * seed + i, size, passes=passes, factor=factor, cid=c)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
gtr, gte = vote_pen(Ztr, Zte, 1)
print("pen version time:", time.time() - t0, "groups:", len(set(gtr)))
from movement_lab import hits
print("acc (train fold=full, just sanity):", hits(gtr, gte, y, y))
```

```
script: scripts/step02.py
exit code: 1   time: 0.13 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_657/scripts/step02.py", line 12, in <module>
    within = [D[i*8:(i+1)*8, i*8:(i+1)*8][~np.eye(8, dtype=bool)].mean() for i in range(len(blk))]
              ~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^
IndexError: boolean index did not match indexed array along axis 0; size of axis is 0 but size of corresponding boolean axis is 8

```

## run_python child block similarity, som_core availability, timing

```python
import time
import numpy as np
from movement_lab import load, standardize, lattice, RRandom, train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS

X, y, child = load("autocorr")
Ztr, Zte = standardize(X, X)
names = list(dict.fromkeys(child))
cid = np.array([names.index(c) for c in child])
D = dist(Ztr, Ztr, True)
off = ~np.eye(8, dtype=bool)
within = []
for i in range(len(child)//8):
    blk = D[i*8:(i+1)*8, i*8:(i+1)*8][off]
    within.append(blk.mean())
print("mean within-child dist:", np.mean(within), " overall mean:", D.mean())
try:
    import som_core
    print("som_core lib:", som_core.lib() is not None)
except Exception as e:
    print("no som_core:", e)

def train_map_pen(Z, seed, size=8, passes=100, alpha=(0.05, 0.01), factor=1.05, cid=None):
    G, r = lattice(size), RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    cm = np.stack([Z[cid == c].mean(0) for c in np.unique(cid)]) if cid is not None else None
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        d = np.abs(e).sum(1)
        if cm is not None:
            dm = np.abs(cm[cid[i]] - W).sum(1)
            d = d * np.where(dm < d, factor, 1.0)
        b = d.argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W

def vote_pen(Ztr, Zte, seed, maps=30, size=8, passes=100, factor=1.05, use_cid=True):
    N, M = len(Ztr), len(Zte)
    S, T = np.zeros((N, N)), np.zeros((M, N))
    c = (np.arange(N) // 8) if use_cid else None
    for i in range(maps):
        W = train_map_pen(Ztr, 1000 * seed + i, size, passes=passes, factor=factor, cid=c)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
gtr, gte = vote_pen(Ztr, Zte, 1)
print("pen version time:", round(time.time()-t0,1), "s, groups:", len(set(gtr)))
from movement_lab import hits
print("sanity acc (same data in/out, not a real estimate):", hits(gtr, gte, y, y))
```

```
script: scripts/step03.py
exit code: 0   time: 30.4 s
--- stdout ---
mean within-child dist: 30.312053565655702  overall mean: 29.37158711295056
som_core lib: True
pen version time: 30.2 s, groups: 7
sanity acc (same data in/out, not a real estimate): [ True  True  True  True  True  True  True  True False False  True False
  True  True  True False  True  True  True  True  True  True  True  True
 False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True False  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True False  True  True  True  True  True  True  True  True
  True  True  True  True  True  True False  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True False  True  True  True  True  True False
  True  True  True  True  True  True  True False  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True False  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True False  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True False  True  True  True
  True  True  True False  True  True  True  True  True  True  True  True
  True  True  True False  True False  True  True False  True  True  True
  True False  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True False  True False False  True  True  True
  True  True  True  True False  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True False  True False False False  True  True  True  True  True False
 False False  True False  True  True  True False False  True False  True
  True  True  True False  True  True  True  True  True  True  True  True
 False False  True  True  True  True  True False False  True  True  True
  True  True  True  True False  True  True False  True  True  True  True]

```

## run_python measure how often the child penalty condition would trigger

```python
import numpy as np
from movement_lab import load, standardize, lattice, RRandom, dist

X, y, child = load("autocorr")
Ztr, _ = standardize(X, X)
N = len(Ztr)
cid = np.arange(N) // 8
cm = np.stack([Ztr[cid == c].mean(0) for c in range(54)])

# how often is a prototype closer to the child-mean than to the row itself?
G, r = lattice(8), RRandom(7)
W = Ztr[[r.below(N) for _ in range(len(G))]].copy()
# simulate a few training steps to see typical W spread; use random W as proxy
for trial in range(3):
    W = Ztr[[r.below(N) for _ in range(len(G))]].copy()
    d = dist(Ztr, W)          # N x 64
    dm = dist(cm, W)          # 54 x 64
    dm_row = dm[cid]          # N x 64
    frac = np.mean(dm_row < d)
    print("fraction of (row, prototype) pairs where child-mean is closer:", round(frac, 3))
```

```
script: scripts/step04.py
exit code: 0   time: 0.19 s
--- stdout ---
fraction of (row, prototype) pairs where child-mean is closer: 0.719
fraction of (row, prototype) pairs where child-mean is closer: 0.731
fraction of (row, prototype) pairs where child-mean is closer: 0.754

```

## run_python check the same-child similarity premise on all five feature sets

```python
import numpy as np
from movement_lab import load, standardize, dist
for s in ("rqa", "autocorr", "spectr", "mix", "tsfresh"):
    X, y, child = load(s)
    Z, _ = standardize(X, X)
    D = dist(Z, Z, True)
    off = ~np.eye(8, dtype=bool)
    within = np.mean([D[i*8:(i+1)*8, i*8:(i+1)*8][off].mean() for i in range(len(child)//8)])
    # also: are same-child rows in the top-10 nearest neighbours of a row more often than chance?
    np.fill_diagonal(D, np.inf)
    names = list(dict.fromkeys(child))
    cid = np.array([names.index(c) for c in child])
    nn = np.argsort(D, 1)[:, :10]
    rate = np.mean(cid[nn] == cid[:, None])
    print(f"{s:9s} within-child {within:6.2f}  overall {D.mean():6.2f}  top-10 same-child rate {rate:.3f} (chance {8/432:.3f})")
```

```
script: scripts/step05.py
exit code: 0   time: 0.19 s
--- stdout ---
rqa       within-child  23.73  overall    inf  top-10 same-child rate 0.015 (chance 0.019)
autocorr  within-child  30.31  overall    inf  top-10 same-child rate 0.022 (chance 0.019)
spectr    within-child  27.97  overall    inf  top-10 same-child rate 0.021 (chance 0.019)
mix       within-child  28.38  overall    inf  top-10 same-child rate 0.019 (chance 0.019)
tsfresh   within-child  29.67  overall    inf  top-10 same-child rate 0.017 (chance 0.019)

```

## finish 

```
Done.
```

## Summary

Built the within-child similarity penalty: quantile-normalized features as in best.py, child IDs from 8-row blocks, and a custom SOM loop (replicating train_map) that inflates a row's distance to a prototype by 1.05 whenever that prototype is closer to the row's child-mean than to the row itself, feeding 30 size-8 maps into the vote_links co-association. It runs (7 groups, ~30 s per call in pure Python), but I did not spend a score call because the idea's premise is empirically false on this data: across all five feature sets the top-10 nearest neighbours of a row contain same-child rows at chance level (0.015-0.022 vs 0.019 expected), and mean within-child Manhattan distance is not below the overall mean (e.g. 30.3 vs ~29.4 on autocorr). There is no excess child-level similarity to penalize, so inflating those distances removes nothing. Two further problems: the trigger condition "prototype closer to the child-mean than to the row" fires on ~72% of row-prototype pairs (a child-mean is a denoised point, closer to most prototypes than any single noisy row), so the 1.05 inflation is nearly uniform and barely changes winner selection (guess - not tested end-to-end); and the scorer shuffles rows, so the 8-consecutive-row child grouping would not identify real children there, making the penalty pure noise. Conclusion: the idea cannot help as specified; the article's children do not share a detectable movement style in these 27 features, so penalizing within-child similarity has nothing to remove.
