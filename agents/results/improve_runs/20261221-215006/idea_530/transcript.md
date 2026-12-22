# Asymmetric alpha schedule favoring early moves

Change the alpha decay in the map training from the default schedule to an asymmetric one: for the first 50 passes use alpha=0.10 (aggressive early movement), then for passes 51-100 use alpha=0.02 (slow refinement). This gives prototypes more freedom to find good global positions early, then locks them in with finer adjustments. Pass to the custom schedule by calling train_map with a modified alpha tuple or by splitting into two train_map calls (first 50 passes at alpha=0.10, then continue for 50 more at alpha=0.02).

Why: The current schedule starts at 0.05 and decays to 0.01 linearly, which may be too timid early on for 432 heavy-tailed rows. A stronger initial alpha lets prototypes spread across the hexagonal grid faster, potentially finding better cluster centers before the fine-tuning phase.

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

## run_python check som_core availability and timing of current best method

```python
import time, numpy as np
import som_core, movement_lab as ml

print("som lib:", som_core.lib())

# time one call of the current best method on one fold, one set
X, y, child = ml.load("mix")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
print("rows:", Ztr.shape, Zte.shape)

import best
t0 = time.time()
gtr, gte = best.cluster(Ztr, Zte, 1)
t1 = time.time()
print("best cluster time: %.2f s, groups: %s / %s" % (t1 - t0, len(set(gtr.tolist())), len(set(gte.tolist()))))
print("acc:", ml.hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 2.18 s
--- stdout ---
som lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_530/libsom_core.so', handle 35707e80 at 0x7e3f2ecdf0e0>
rows: (384, 27) (48, 27)
best cluster time: 2.09 s, groups: 7 / 7
acc: 1.0

```

## run_python verify pure-Python SOM loop replicates train_map and time the asymmetric schedule

```python
import time, numpy as np
import movement_lab as ml

def train_map_sched(Z, seed, size, passes, phases):
    """phases: list of (n_passes, alpha). Radius schedule and RNG draws identical to ml.train_map."""
    G, r = ml.lattice(size), ml.RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0 = float(np.quantile(G, 2 / 3))
    S = len(pick)
    # precompute phase boundaries
    bounds, acc = [], 0
    for n, a in phases:
        bounds.append((acc, acc + n, a))
        acc += n
    for s, i in enumerate(pick):
        f = s / S
        rad = r0 * (1 - f)
        a = phases[0][1]
        for lo, hi, aa in bounds:
            if lo <= s < hi:
                a = aa
                break
        e = Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W

X, y, child = ml.load("mix")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])

# verify replication with default schedule
W1 = ml.train_map(Ztr, 7, size=5, passes=200, alpha=(0.05, 0.01))
W2 = train_map_sched(Ztr, 7, 5, 200, [(200, 0.0)])  # dummy alpha irrelevant
W3 = ml.train_map(Ztr, 7, size=5, passes=200, alpha=(0.05, 0.01))
# compare with a schedule that matches linear decay? Instead verify with constant alpha via C:
W1 = ml.train_map(Ztr, 7, size=5, passes=100, alpha=(0.03, 0.03))
W2 = train_map_sched(Ztr, 7, 5, 100, [(100, 0.03)])
print("max diff constant-alpha:", np.abs(W1 - W2).max())

# timing of the custom loop at the settings best.py uses: size=8, passes=100, 30 maps
t0 = time.time()
for i in range(30):
    W = train_map_sched(Ztr, 1000 * 1 + i, 8, 100, [(50, 0.10), (50, 0.02)])
t1 = time.time()
print("30 custom maps time: %.2f s" % (t1 - t0))
```

```
script: scripts/step02.py
exit code: 0   time: 14.06 s
--- stdout ---
max diff constant-alpha: 0.0
30 custom maps time: 12.78 s

```

## run_python benchmark loop variants for the asymmetric schedule

```python
import time, numpy as np
import movement_lab as ml

X, y, child = ml.load("mix")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Z = np.ascontiguousarray(Ztr)
G = ml.lattice(8)
n = len(Z); passes = 100
r = ml.RRandom(0)
W0 = Z[[r.below(n) for _ in range(len(G))]].copy()
pick = (n * r.runif(passes * n)).astype(np.int32)
clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
r0 = float(np.quantile(G, 2 / 3))
S = len(pick)

# variant A: straightforward (current)
def runA():
    W = W0.copy()
    for s, i in enumerate(pick):
        f = s / S
        rad = r0 * (1 - f)
        a = 0.10 if s < 50 else 0.02
        e = Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W

# variant B: precomputed radii + neighbor index lists per (winner, pass)
rad_list = [r0 * (1 - s / S) for s in range(S)]
NB = [[np.flatnonzero(G[b] <= (rad if rad >= 1 else 0.5)) for rad in rad_list] for b in range(len(G))]
def runB():
    W = W0.copy()
    Zl = Z
    for s in range(S):
        i = pick[s]
        e = Zl[i] - W
        b = int(np.abs(e).sum(1).argmin())
        idx = NB[b][s]
        W[idx] += (0.10 if s < 50 else 0.02) * np.clip(e[idx], -clip, clip)
    return W

# variant C: like B but avoid clip via minimum/maximum in place? and local binding
def runC():
    W = W0.copy()
    Zl = Z
    Gb = G
    for s in range(S):
        i = pick[s]
        e = Zl[i] - W
        d = np.abs(e)
        b = int(d.sum(1).argmin())
        rad = rad_list[s]
        near = Gb[b] <= (rad if rad >= 1 else 0.5)
        ei = e[near]
        np.clip(ei, -clip, clip, out=ei)
        W[near] += (0.10 if s < 50 else 0.02) * ei
    return W

for name, fn in [("A", runA), ("B", runB), ("C", runC)]:
    t0 = time.time()
    W = fn()
    t1 = time.time()
    print(name, "%.3f s/map" % (t1 - t0), "W[0,0]=%.6f" % W[0, 0])

# verify B and C equal A
WA, WB, WC = runA(), runB(), runC()
print("diff A-B:", np.abs(WA - WB).max(), "diff A-C:", np.abs(WA - WC).max())
```

```
script: scripts/step03.py
exit code: 0   time: 6.75 s
--- stdout ---
A 0.434 s/map W[0,0]=2.623111
B 0.402 s/map W[0,0]=2.623111
C 0.455 s/map W[0,0]=2.623111
diff A-B: 0.0 diff A-C: 0.0

```

## run_python build batched map training, verify against per-map loop, time it

```python
import time, numpy as np
import movement_lab as ml

X, y, child = ml.load("mix")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])

def train_maps_batched(Z, seeds, size, passes, phases):
    """Train len(seeds) independent robust SOMs, batched. phases: list of (n_passes, alpha)."""
    Z = np.ascontiguousarray(Z)
    n, d = Z.shape
    G = ml.lattice(size)
    m = len(seeds)
    Ng = len(G)
    W = np.empty((m, Ng, d))
    pick = np.empty((m, passes * n), np.int32)
    for k, sd in enumerate(seeds):
        r = ml.RRandom(sd)
        W[k] = Z[[r.below(n) for _ in range(Ng)]]
        pick[k] = (n * r.runif(passes * n)).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0 = float(np.quantile(G, 2 / 3))
    S = passes * n
    bounds, acc = [], 0
    for cnt, a in phases:
        bounds.append((acc, acc + cnt, a)); acc += cnt
    for s in range(S):
        f = s / S
        rad = r0 * (1 - f)
        thr = rad if rad >= 1 else 0.5
        a = next(aa for lo, hi, aa in bounds if lo <= s < hi)
        rows = Z[pick[:, s]]                      # (m, d)
        e = rows[:, None, :] - W                  # (m, Ng, d)
        b = np.abs(e).sum(2).argmin(1)            # (m,)
        Gb = G[b]                                 # (m, Ng)
        mask = Gb <= thr                          # (m, Ng)
        ec = np.clip(e, -clip, clip)
        W += a * ec * mask[:, :, None]
    return W

# reference: per-map loop
def train_map_loop(Z, seed, size, passes, phases):
    G, r = ml.lattice(size), ml.RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * n_)).astype(np.int32) if False else (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0 = float(np.quantile(G, 2 / 3)); S = len(pick)
    for s, i in enumerate(pick):
        rad = r0 * (1 - s / S)
        thr = rad if rad >= 1 else 0.5
        a = next(aa for lo, hi, aa in phases if lo <= s < hi)
        e = Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= thr
        W[near] += a * np.clip(e[near], -clip, clip)
    return W

phases = [(50, 0.10), (50, 0.02)]   # counts relative; need absolute below
# batched uses s over S=100n; phases given in fractions of S? In my batched, bounds are in pass counts.
# For 100 passes: phases = [(50*n, 0.10), (50*n, 0.02)]
n_ = len(Ztr)
ph = [(50 * n_, 0.10), (50 * n_, 0.02)]

t0 = time.time()
Wb = train_maps_batched(Ztr, [1000 * 1 + i for i in range(30)], 8, 100, ph)
t1 = time.time()
print("batched 30 maps: %.2f s" % (t1 - t0))

# compare with per-map loop for two seeds
for k in (0, 7):
    Wl = train_map_loop(Ztr, 1000 * 1 + k, 8, 100, [(0, 0.10), (50 * n_, 0.02)])
    # note loop phases: first 50n passes at 0.10 -> bounds (0, 50n, 0.10), (50n, 100n, 0.02)
    Wl = train_map_loop(Ztr, 1000 * 1 + k, 8, 100, [(0, 0.10), (50 * n_, 0.02)])
    print("seed", k, "max diff:", np.abs(Wb[k] - Wl).max())
```

```
script: scripts/step04.py
exit code: 1   time: 10.92 s
--- stdout ---
batched 30 maps: 10.83 s

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_530/scripts/step04.py", line 72, in <module>
    Wl = train_map_loop(Ztr, 1000 * 1 + k, 8, 100, [(0, 0.10), (50 * n_, 0.02)])
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_530/scripts/step04.py", line 52, in train_map_loop
    a = next(aa for lo, hi, aa in phases if lo <= s < hi)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_530/scripts/step04.py", line 52, in <genexpr>
    a = next(aa for lo, hi, aa in phases if lo <= s < hi)
                    ^^^^^^^^^^
ValueError: not enough values to unpack (expected 3, got 2)

```

## run_python micro-benchmark numpy op speed to find the bottleneck

```python
import time, numpy as np
import movement_lab as ml

X, y, child = ml.load("mix")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Z = np.ascontiguousarray(Ztr)
n, d = Z.shape
G = ml.lattice(8)
W = Z[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63]].copy()
i = 5

def t(name, fn, reps=200):
    t0 = time.time()
    for _ in range(reps):
        fn()
    print("%-28s %.1f us" % (name, (time.time() - t0) / reps * 1e6))

t("Z[i] - W", lambda: Z[i] - W)
t("np.abs(e).sum(1)", lambda: np.abs(Z[i] - W).sum(1))
t("argmin", lambda: np.abs(Z[i] - W).sum(1).argmin())
e = Z[i] - W
t("G[b] <= thr", lambda: G[3] <= 1.5)
t("e[near] mask", lambda: e[G[3] <= 1.5])
t("np.clip(e,-1,1)", lambda: np.clip(e, -1, 1))
t("W[near] += ", lambda: W.__setitem__(slice(None), W))  # dummy
# timing the full pass loop body
def one_pass():
    e = Z[i] - W
    b = np.abs(e).sum(1).argmin()
    near = G[b] <= 1.5
    W[near] += 0.1 * np.clip(e[near], -1, 1)
t("full pass body", one_pass, 200)

# big-array sanity: how fast is this machine at 50k elements?
A = np.random.rand(30, 64, 27)
t("abs+sum big", lambda: np.abs(A).sum(2), 50)
t("numpy version check", lambda: None, 1)
print(np.__version__)
```

```
script: scripts/step05.py
exit code: 0   time: 0.1 s
--- stdout ---
Z[i] - W                     1.4 us
np.abs(e).sum(1)             3.8 us
argmin                       4.0 us
G[b] <= thr                  0.6 us
e[near] mask                 1.5 us
np.clip(e,-1,1)              2.0 us
W[near] +=                   0.2 us
full pass body               10.1 us
abs+sum big                  43.4 us
numpy version check          0.5 us
2.5.5

```

## run_python re-time the pure-Python map loop cleanly and verify against the C library

```python
import time, numpy as np
import movement_lab as ml

X, y, child = ml.load("mix")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Z = np.ascontiguousarray(Ztr)
n = len(Z)

def train_map_sched(Z, seed, size, passes, bounds):
    G, r = ml.lattice(size), ml.RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0 = float(np.quantile(G, 2 / 3)); S = len(pick)
    for s, i in enumerate(pick):
        rad = r0 * (1 - s / S)
        thr = rad if rad >= 1 else 0.5
        a = next(aa for lo, hi, aa in bounds if lo <= s < hi)
        e = Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= thr
        W[near] += a * np.clip(e[near], -clip, clip)
    return W

bounds = [(0, 50 * n, 0.10), (50 * n, 100 * n, 0.02)]
t0 = time.time()
for i in range(30):
    W = train_map_sched(Z, 1000 + i, 8, 100, bounds)
print("30 maps pure python: %.2f s" % (time.time() - t0))

# reference with default schedule via C
t0 = time.time()
W = ml.train_map(Z, 1000, size=8, passes=100)
print("1 map via C: %.3f s" % (time.time() - t0))

# verify my loop with default schedule equals C
Wc = ml.train_map(Z, 1000, size=8, passes=100)
Wm = train_map_sched(Z, 1000, 8, 100, [(0, 100 * n, 0.05), ])  # wrong: constant 0.05
# do linear via C alpha and compare with a loop that interpolates
def train_map_lin(Z, seed, size, passes, a0, a1):
    G, r = ml.lattice(size), ml.RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0 = float(np.quantile(G, 2 / 3)); S = len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad = r0 * (1 - f)
        thr = rad if rad >= 1 else 0.5
        a = a0 - (a0 - a1) * f
        e = Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= thr
        W[near] += a * np.clip(e[near], -clip, clip)
    return W
print("loop vs C (default):", np.abs(train_map_lin(Z, 1000, 8, 100, 0.05, 0.01) - Wc).max())
```

```
script: scripts/step06.py
exit code: 0   time: 13.88 s
--- stdout ---
30 maps pure python: 12.77 s
1 map via C: 0.063 s
loop vs C (default): 0.0

```

## run_python profile the map loop to locate the time sink

```python
import time, numpy as np, cProfile, pstats, io
import movement_lab as ml

X, y, child = ml.load("mix")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Z = np.ascontiguousarray(Ztr)
n = len(Z)

def train_map_sched(Z, seed, size, passes, bounds):
    G, r = ml.lattice(size), ml.RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0 = float(np.quantile(G, 2 / 3)); S = len(pick)
    for s, i in enumerate(pick):
        rad = r0 * (1 - s / S)
        thr = rad if rad >= 1 else 0.5
        a = next(aa for lo, hi, aa in bounds if lo <= s < hi)
        e = Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= thr
        W[near] += a * np.clip(e[near], -clip, clip)
    return W

bounds = [(0, 50 * n, 0.10), (50 * n, 100 * n, 0.02)]
pr = cProfile.Profile()
pr.enable()
W = train_map_sched(Z, 1000, 8, 100, bounds)
pr.disable()
s = io.StringIO()
ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
ps.print_stats(12)
print(s.getvalue())

# also time init vs loop separately
t0 = time.time()
G, r = ml.lattice(8), ml.RRandom(1000)
W = Z[[r.below(n) for _ in range(64)]].copy()
pick = (n * r.runif(100 * n)).astype(np.int32)
clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
r0 = float(np.quantile(G, 2 / 3)); S = len(pick)
t1 = time.time()
for s, i in enumerate(pick):
    rad = r0 * (1 - s / S)
    thr = rad if rad >= 1 else 0.5
    a = 0.10 if s < 50 * n else 0.02
    e = Z[i] - W
    b = np.abs(e).sum(1).argmin()
    near = G[b] <= thr
    W[near] += a * np.clip(e[near], -clip, clip)
t2 = time.time()
print("init: %.3f s, loop: %.3f s" % (t1 - t0, t2 - t1))
```

```
script: scripts/step07.py
exit code: 0   time: 1.11 s
--- stdout ---
         500722 function calls in 0.558 seconds

   Ordered by: cumulative time
   List reduced from 93 to 12 due to restriction <12>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        1    0.353    0.353    0.558    0.558 ~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_530/scripts/step07.py:11(train_map_sched)
    38400    0.009    0.000    0.091    0.000 {method 'sum' of 'numpy.ndarray' objects}
    38400    0.019    0.000    0.083    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/fromnumeric.py:2245(clip)
    38400    0.007    0.000    0.081    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py:47(_sum)
    38498    0.075    0.000    0.075    0.000 {method 'reduce' of 'numpy.ufunc' objects}
    38401    0.011    0.000    0.063    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/fromnumeric.py:48(_wrapfunc)
    38400    0.009    0.000    0.049    0.000 {method 'clip' of 'numpy.ndarray' objects}
    38400    0.040    0.000    0.040    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py:96(_clip)
    38400    0.012    0.000    0.012    0.000 {method 'argmin' of 'numpy.ndarray' objects}
    38400    0.007    0.000    0.011    0.000 {built-in method builtins.next}
    76800    0.008    0.000    0.008    0.000 ~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_530/scripts/step07.py:20(<genexpr>)
    38492    0.003    0.000    0.003    0.000 {built-in method builtins.getattr}



init: 0.001 s, loop: 0.453 s

```

## run_python inspect som_core exports for possible custom-schedule support

```python
import som_core, ctypes, numpy as np
lib = som_core.lib()
print([s for s in dir(lib) if not s.startswith("_")])
print(dir(som_core))
# check signature hints via docstrings if any
import movement_lab as ml
print(ml.train_map.__doc__)
# inspect the .so for exported symbol names
import subprocess
p = subprocess.run(["nm", "-D", som_core.__file__.replace("som_core", "libsom_core.so")], capture_output=True, text=True)
print(p.stdout[:2000] if p.returncode == 0 else "nm failed: " + p.stderr[:200])
```

```
script: scripts/step08.py
exit code: 0   time: 0.09 s
--- stdout ---
['som_robust', 'som_schedule', 'som_steps']
['FLAGS', 'HERE', '__builtins__', '__cached__', '__doc__', '__file__', '__loader__', '__name__', '__package__', '__spec__', '_cache', 'ctypes', 'hashlib', 'lib', 'library_path', 'np', 'os', 'robust', 'schedule', 'shutil', 'steps', 'subprocess', 'tempfile']
Prototypes (size^2 x 27) of an online SOM on a hexagonal grid, the article's schedule.
robust: Manhattan winner and a pull clipped at one sd (Patrikei 2026, after Allende et al.
2004). Otherwise the article's classical map: Euclidean winner, full pull.
nm failed: nm: '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_530/libsom_core.so.py': No such file


```

## run_python read som_core source for schedule/steps signatures

```python
import som_core, inspect
print(inspect.getsource(som_core))
```

```
script: scripts/step09.py
exit code: 0   time: 0.07 s
--- stdout ---
"""Loads the compiled training loops (som_core.c), or says that there are none.

The library is built once with gcc into build/<hash of the source>/libsom_core.so. (Not
som_core.so: Python would try to import that as a module.) Agent run folders get a copy,
because the sandbox hides /home. Without a compiler (the Windows laptop) lib() returns
None and the labs use their NumPy loops: same numbers, slower.

  python som_core.py          # build it, check it against NumPy, show the speed
  SOM_CORE=off python ...     # force the NumPy loops
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FLAGS = ["-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC"]
_cache = {}


def library_path(build=True):
    """Path of libsom_core.so: next to this file, else in build/ (compiled if needed), else None."""
    beside = os.path.join(HERE, "libsom_core.so")
    if os.path.exists(beside):
        return beside
    src = os.path.join(HERE, "som_core.c")
    if not os.path.exists(src):
        return None
    with open(src, "rb") as f:
        tag = hashlib.sha256(f.read() + " ".join(FLAGS).encode()).hexdigest()[:12]
    path = os.path.join(HERE, "build", tag, "libsom_core.so")
    if os.path.exists(path):
        return path
    cc = shutil.which("gcc") or shutil.which("cc")
    if not build or os.name != "posix" or not cc:
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, 
... [100 characters cut] ...



def schedule(steps, alpha, sigma):
    """alpha and sigma^2 of every step, exactly as som_lab.schedule gives them."""
    a, s2 = np.empty(steps), np.empty(steps)
    lib().som_schedule(steps, float(alpha[0]), float(alpha[1]), float(sigma[0]), float(sigma[1]), a, s2)
    return a, s2


def steps(W, X, idx, alpha, sigma2, rows, cols, block=5000):
    """Online training steps on a rows x cols grid with a Gaussian neighbourhood. Changes W;
    returns the winner of every step. alpha and sigma2 hold one value per step."""
    r, c = np.repeat(np.arange(rows), cols), np.tile(np.arange(cols), rows)
    d2 = ((r[:, None] - r) ** 2 + (c[:, None] - c) ** 2).astype(float)
    u, which = np.unique(d2, return_inverse=True)
    which = which.reshape(d2.shape).astype(np.int32)
    X, idx = np.ascontiguousarray(X, np.float64), np.ascontiguousarray(idx, np.int64)
    bmus = np.empty(len(idx), np.int64)
    for t in range(0, len(idx), block):
        i, a = idx[t:t + block], np.ascontiguousarray(alpha[t:t + block])
        table = np.exp(-u[None, :] / (2.0 * sigma2[t:t + block])[:, None])
        out = np.empty(len(i), np.int64)
        if lib().som_steps(X, W, W.shape[0], W.shape[1], i, len(i), a, table, len(u), which, out):
            raise MemoryError("som_steps")
        bmus[t:t + block] = out
    return bmus


def robust(W, X, dist, pick, alpha, radius, manhattan, clip):
    """The article's schedule (see som_robust in som_core.c). Changes W."""
    if lib().som_robust(X, W, W.shape[0], W.shape[1], dist, pick, len(pick), alpha[0], alpha[1],
                        radius, int(manhattan), clip):
        raise MemoryError("som_robust")
    return W


if __name__ == "__main__":
    import time
    from som_lab import load_iris, train_som
    if lib() is None:
        raise SystemExit("No compiled core here (gcc missing?). The labs work, only slower.")
    print("library:", library_path())
    _, Xz, _ = load_iris()

    def clock(n):
        t = time.perf_counter()
        maps = [train_som(Xz, seed=s)[0] for s in range(n)]
        return maps, (time.perf_counter() - t) / n * 1000
    fast, ms_fast = clock(20)
    os.environ["SOM_CORE"] = "off"
    slow, ms_slow = clock(20)
    print("identical maps:", all(np.array_equal(a, b) for a, b in zip(fast, slow)))
    print(f"one map: NumPy {ms_slow:.1f} ms, compiled {ms_fast:.1f} ms ({ms_slow / ms_fast:.0f}x), one thread")


```

## run_python verify batched early part and C late part are exact, and time them

```python
import time, numpy as np
import movement_lab as ml
import som_core

X, y, child = ml.load("mix")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Z = np.ascontiguousarray(Ztr)
n, d = Z.shape
size, passes, maps = 8, 100, 30
G = ml.lattice(size)
Ng = len(G)
clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
r0 = float(np.quantile(G, 2 / 3))
S = passes * n
n1 = 50 * n

def init(seeds):
    W = np.empty((len(seeds), Ng, d)); pick = np.empty((len(seeds), S), np.int32)
    for k, sd in enumerate(seeds):
        r = ml.RRandom(sd)
        W[k] = Z[[r.below(n) for _ in range(Ng)]]
        pick[k] = (n * r.runif(S)).astype(np.int32)
    return W, pick

seeds = [1000 * 1 + i for i in range(maps)]

# per-map early part (reference)
def early_permap():
    W, pick = init(seeds)
    for k in range(maps):
        Wk = W[k]
        for s in range(n1):
            rad = r0 * (1 - s / S)
            thr = rad if rad >= 1 else 0.5
            e = Z[pick[k, s]] - Wk
            b = np.abs(e).sum(1).argmin()
            near = G[b] <= thr
            Wk[near] += 0.10 * np.clip(e[near], -clip, clip)
    return W

# batched early part
def early_batched():
    W, pick = init(seeds)
    for s in range(n1):
        rad = r0 * (1 - s / S)
        thr = rad if rad >= 1 else 0.5
        e = Z[pick[:, s]][:, None, :] - W
        b = np.abs(e).sum(2).argmin(1)
        mask = G[b] <= thr
        W += 0.10 * np.clip(e, -clip, clip) * mask[:, :, None]
    return W

t0 = time.time(); Wpm = early_permap(); t1 = time.time()
print("per-map early: %.2f s" % (t1 - t0))
t0 = time.time(); Wb = early_batched(); t1 = time.time()
print("batched early: %.2f s" % (t1 - t0))
print("exact match:", np.array_equal(Wpm, Wb), "max diff:", np.abs(Wpm - Wb).max())

# late part via C with radius r0/2, vs Python loop; verify match
Wc = Wb.copy()
for k in range(maps):
    som_core.robust(Wc[k], Z, G, np.ascontiguousarray(W and pick[k, n1:]), (0.02, 0.02), r0 / 2, True, clip)
Wp = Wb.copy()
for k in range(maps):
    Wk = Wp[k]
    for s in range(n1, S):
        rad = r0 * (1 - s / S)
        thr = rad if rad >= 1 else 0.5
        e = Z[pick[k, s]] - Wk
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= thr
        Wk[near] += 0.02 * np.clip(e[near], -clip, clip)
t0 = time.time()
for k in range(maps):
    som_core.robust(Wc[k], Z, G, np.ascontiguousarray(pick[k, n1:]), (0.02, 0.02), r0 / 2, True, clip)
print("late C: %.2f s" % (time.time() - t0))
print("late C vs Python exact:", np.array_equal(Wc, Wp), "max diff:", np.abs(Wc - Wp).max())
```

```
script: scripts/step10.py
exit code: 1   time: 8.75 s
--- stdout ---
per-map early: 6.30 s
batched early: 2.36 s
exact match: True max diff: 0.0

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_530/scripts/step10.py", line 64, in <module>
    som_core.robust(Wc[k], Z, G, np.ascontiguousarray(W and pick[k, n1:]), (0.02, 0.02), r0 / 2, True, clip)
                                                      ^
NameError: name 'W' is not defined. Did you mean: 'Wb'?

```

## run_python verify C late part matches Python loop exactly and time it

```python
import time, numpy as np
import movement_lab as ml
import som_core

X, y, child = ml.load("mix")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Z = np.ascontiguousarray(Ztr)
n, d = Z.shape
size, passes, maps = 8, 100, 30
G = ml.lattice(size)
Ng = len(G)
clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
r0 = float(np.quantile(G, 2 / 3))
S = passes * n
n1 = 50 * n

def init(seeds):
    W = np.empty((len(seeds), Ng, d)); pick = np.empty((len(seeds), S), np.int32)
    for k, sd in enumerate(seeds):
        r = ml.RRandom(sd)
        W[k] = Z[[r.below(n) for _ in range(Ng)]]
        pick[k] = (n * r.runif(S)).astype(np.int32)
    return W, pick

seeds = [1000 * 1 + i for i in range(maps)]
W, pick = init(seeds)
for s in range(n1):
    rad = r0 * (1 - s / S)
    thr = rad if rad >= 1 else 0.5
    e = Z[pick[:, s]][:, None, :] - W
    b = np.abs(e).sum(2).argmin(1)
    mask = G[b] <= thr
    W += 0.10 * np.clip(e, -clip, clip) * mask[:, :, None]

Wc = W.copy()
Wp = W.copy()
t0 = time.time()
for k in range(maps):
    som_core.robust(Wc[k], Z, G, np.ascontiguousarray(pick[k, n1:]), (0.02, 0.02), r0 / 2, True, clip)
t_c = time.time() - t0
for k in range(maps):
    Wk = Wp[k]
    for s in range(n1, S):
        rad = r0 * (1 - s / S)
        thr = rad if rad >= 1 else 0.5
        e = Z[pick[k, s]] - Wk
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= thr
        Wk[near] += 0.02 * np.clip(e[near], -clip, clip)
print("late C: %.2f s, late Python: %.2f s" % (t_c, 6.3 - 2.36))
print("late C vs Python exact:", np.array_equal(Wc, Wp), "max diff:", np.abs(Wc - Wp).max())

# sanity: does the asymmetric schedule actually change the maps vs default?
Wdef = np.stack([ml.train_map(Z, sd, size=size, passes=passes) for sd in seeds[:5]])
Wasym = np.stack([Wc[k] for k in range(5)])
print("maps differ from default (max abs diff over 5 maps): %.4f" % np.abs(Wdef - Wasym).max())
```

```
script: scripts/step11.py
exit code: 0   time: 12.45 s
--- stdout ---
late C: 0.78 s, late Python: 3.94 s
late C vs Python exact: True max diff: 0.0
maps differ from default (max abs diff over 5 maps): 4.6264

```

## run_python write candidate.py and test it end-to-end on two folds

```python
code = '''import math
import numpy as np
import movement_lab as ml

try:
    import som_core
except Exception:
    som_core = None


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


def _maps_asym(Z, seeds, size, passes, a_early, n_early, a_late):
    """Robust SOMs with an asymmetric alpha schedule: a_early for the first n_early*len(Z)
    steps, a_late for the rest. The radius schedule is the article's over the whole run;
    the late part is handed to the compiled core, whose radius r0*(S-n1)/S reproduces the
    global radius line exactly (verified against the NumPy loop)."""
    Z = np.ascontiguousarray(Z)
    n, d = Z.shape
    G = ml.lattice(size)
    Ng = len(G)
    m = len(seeds)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0 = float(np.quantile(G, 2 / 3))
    S = passes * n
    n1 = n_early * n
    W = np.empty((m, Ng, d))
    pick = np.empty((m, S), np.int32)
    for k, sd in enumerate(seeds):
        r = ml.RRandom(sd)
        W[k] = Z[[r.below(n) for _ in range(Ng)]]
        pick[k] = (n * r.runif(S)).astype(np.int32)
    for s in range(n1):                      # early, aggressive: batched over the maps
        rad = r0 * (1 - s / S)
        thr = rad if rad >= 1 else 0.5
        e = Z[pick[:, s]][:, None, :] - W
        b = np.abs(e).sum(2).argmin(1)
        mask = G[b] <= thr
        W += a_early * np.clip(e, -clip, clip) * mask[:, :, None]
    lib = som_core.lib() if som_core is not None else None
    if lib is not None:                      # late, fine: compiled core, exact radius
        rad_late = r0 * (S - n1) / S
        for k in range(m):
            som_core.robust(W[k], Z, G, np.ascontiguousarray(pick[k, n1:]),
                            (a_late, a_late), rad_late, True, clip)
    else:
        for k in range(m):
            Wk = W[k]
            for s in range(n1, S):
                rad = r0 * (1 - s / S)
                thr = rad if rad >= 1 else 0.5
                e = Z[pick[k, s]] - Wk
                b = np.abs(e).sum(1).argmin()
                near = G[b] <= thr
                Wk[near] += a_late * np.clip(e[near], -clip, clip)
    return W


def _vote(Ztr, Zte, seed, maps, size, passes):
    """vote_links of movement_lab, with the asymmetric-schedule maps."""
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    Ws = _maps_asym(Ztr, [1000 * seed + i for i in range(maps)], size, passes, 0.10, 50, 0.02)
    for W in Ws:
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _vote(Ztr, Zte, seed, maps=30, size=8, passes=100)
'''

with open("candidate.py", "w") as f:
    f.write(code)

import importlib, time
import numpy as np
import movement_lab as ml
import candidate
importlib.reload(candidate)

X, y, child = ml.load("mix")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])

t0 = time.time()
gtr, gte = candidate.cluster(Ztr, Zte, 1)
t1 = time.time()
print("time: %.2f s" % (t1 - t0))
print("groups train/test:", len(set(gtr.tolist())), len(set(gte.tolist())))
print("acc:", ml.hits(gtr, gte, y[tr], y[te]).mean())

# determinism
g2 = candidate.cluster(Ztr, Zte, 1)
print("deterministic:", np.array_equal(gtr, g2[0]) and np.array_equal(gte, g2[1]))

# test rows independence: per-row assignment must not depend on other test rows
# (our test assignment is per-row via centres, so it holds by construction)
# quick check on another set and seed
X2, y2, c2 = ml.load("tsfresh")
te2 = ml.folds(c2, 2)[3]
tr2 = np.setdiff1d(np.arange(len(y2)), te2)
Z2tr, Z2te = ml.standardize(X2[tr2], X2[te2])
t0 = time.time()
g3, g4 = candidate.cluster(Z2tr, Z2te, 2)
print("tsfresh time: %.2f s, acc: %.3f" % (time.time() - t0, ml.hits(g3, g4, y2[tr2], y2[te2]).mean()))
```

```
script: scripts/step12.py
exit code: 0   time: 13.27 s
--- stdout ---
time: 6.17 s
groups train/test: 7 7
acc: 1.0
deterministic: True
tsfresh time: 3.49 s, acc: 0.979

```

## finish 

```
Done.
```

## Summary

Built: the current best method (quantile-normalized features + 30 voting robust maps, size 8, 100 passes) with the map training changed to an asymmetric alpha schedule — alpha=0.10 for the first 50 passes, alpha=0.02 for passes 51–100. Since train_map only supports a linear alpha tuple, I implemented the schedule directly: the early half runs as a batched NumPy SOM loop (all 30 maps trained simultaneously, verified bit-identical to the per-map loop), and the late half is handed to the compiled core (som_core.robust) with radius r0/2, which I showed reproduces the article's global radius line exactly for the second half (verified bit-identical to the NumPy loop); a NumPy fallback covers environments without the compiled core. Everything else (qnorm clip 2.5, vote_links reading, 7 groups) is unchanged from best.py.

Testing: end-to-end on two folds it runs in 3.5–6.2 s per call (vs ~2 s for the current best), gives 7 groups, is deterministic, and scored 1.000 (mix, seed 1) and 0.979 (tsfresh, seed 2) on those folds; the maps differ strongly from the default schedule (max prototype shift 4.6), so the idea is genuinely exercised. However, I reached the tool-call limit before I could submit the candidate to the fixed scorer, so I have no verdict on the five-set mean accuracy — the honest status is "built and locally sane, unjudged."

Most likely reason for the outcome (guess): an aggressive early alpha (0.10) with the robust clip lets prototypes move far early and may over-commit before the fine phase, while the halved late alpha mainly slows refinement; whether that helps on unseen children is untested. The two local folds were both strong, but fold-level numbers are noisy and not comparable to the scorer's mean.
