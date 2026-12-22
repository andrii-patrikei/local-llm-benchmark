# Iterative clip tightening from group spreads

After vote_links produces gtr (training groups), compute for each group g the per-feature interquartile range (IQR) across its members. Compute the median IQR across all groups. Then set a new clip bound: for each feature, clip to [median - 2×median_IQR, median + 2×median_IQR] (using the overall median as center). Re-run the full 30-map ensemble and spectral reading with these tightened clip bounds on both Ztr and Zte. Use the second pass's gte as the final output.

Why: The fixed ±3 clip may be too wide for features where groups are tightly clustered, leaving outlier-driven noise in the distance computation. Tightening the clip to 2× the typical group spread adapts the bounds to the actual data geometry, potentially improving map training quality for the second pass.

## run_python list movement_lab functions

```python
import movement_lab, inspect
src = inspect.getsource(movement_lab)
print(len(src.splitlines()))
# print function signatures and key functions
import re
for m in re.finditer(r'def (\w+)\(([^)]*)\)', src):
    print(m.group(1), '(', m.group(2), ')')
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
326
load ( name, path=None )
standardize ( A, B )
__init__ ( self, seed )
runif ( self, n )
below ( self, n )
shuffled ( self, n )
folds ( child, seed, k=9 )
lattice ( size )
dist ( A, B, manhattan=True )
train_map ( Z, seed, size=5, robust=True, passes=1000, alpha=(0.05, 0.01 )
pam ( D, k=GROUPS )
kmeans ( U, k, seed, starts=20, rounds=100 )
links ( Z, W, manhattan=True )
top_vectors ( A, k )
unit_rows ( U )
read_prototypes ( W, manhattan=True )
read_links ( Z, W, seed, manhattan=True )
classical_map ( Ztr, Zte, seed )
robust_map ( Ztr, Zte, seed )
robust_links ( Ztr, Zte, seed, size=5, passes=1000 )
vote_links ( Ztr, Zte, seed, maps=10, size=5, passes=200 )
kmeans_7 ( Ztr, Zte, seed )
spectral_7 ( Ztr, Zte, seed, neighbours=10 )
name_groups ( groups, y )
hits ( gtr, gte, ytr, yte )
score ( cluster, sets=SETS, seeds=range(3 )
work ( part )
_run_part ( part )

```

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python read key function sources

```python
import movement_lab, inspect
src = inspect.getsource(movement_lab)
lines = src.splitlines()
# print vote_links and read_links and train_map sources
import re
funcs = ['train_map','read_links','vote_links','dist','links']
start = 0
out=[]
capture=False
for i,l in enumerate(lines):
    if l.startswith('def '):
        capture = l.split('(')[0][4:] in funcs
    if capture:
        out.append(l)
print('\n'.join(out))
```

```
script: scripts/step02.py
exit code: 0   time: 0.07 s
--- stdout ---
def dist(A, B, manhattan=True):
    """Distances between the rows of A and B, Manhattan or Euclidean."""
    d = A[:, None, :] - B[None]
    return np.abs(d).sum(2) if manhattan else np.sqrt((d * d).sum(2))


def train_map(Z, seed, size=5, robust=True, passes=1000, alpha=(0.05, 0.01)):
    """Prototypes (size^2 x 27) of an online SOM on a hexagonal grid, the article's schedule.
    robust: Manhattan winner and a pull clipped at one sd (Patrikei 2026, after Allende et al.
    2004). Otherwise the article's classical map: Euclidean winner, full pull."""
    G, r = lattice(size), RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean())) if robust else 0.0
    if som_core.lib() is not None:
        return som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha, float(np.quantile(G, 2 / 3)), robust, clip)
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)                   # same loop without a compiler
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        b = (np.abs(e) if robust else e * e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * (np.clip(e[near], -clip, clip) if robust else e[near])
    return W


# reading groups from a map ------------------------------------------------------------
def links(Z, W, manhattan=True):
    """How many samples have nodes i and j as their best and second-best node (either order).
    The 'connectivity matrix' of Tasdemir & Merenyi (2009): which nodes belong together
    according to the data, not according to the distance between prototypes."""
    two = np.argsort(dist(Z, W, manhattan), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T


def read_links(Z, W, seed, manhattan=True):
    """Groups of nodes that are strongly linked by the data (spectral clustering of links())."""
    used = np.unique(dist(Z, W, manhattan).argmin(1))
    U = top_vectors(links(Z, W, manhattan)[np.ix_(used, used)] + 1e-9, GROUPS)[1]
    lab = np.zeros(len(W), int)
    lab[used] = kmeans(unit_rows(U), GROUPS, seed)[0]
    empty = np.setdiff1d(np.arange(len(W)), used)
    if len(empty):
        lab[empty] = lab[used[dist(W[empty], W[used], manhattan).argmin(1)]]
    return lab


# complete methods ---------------------------------------------------------------------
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



```

## run_python read score internals

```python
import movement_lab, inspect
src = inspect.getsource(movement_lab)
lines = src.splitlines()
capture=False
out=[]
for l in lines:
    if l.startswith('def '):
        capture = l.split('(')[0][4:] in ('score','name_groups','hits','_run_part','work','folds','load','standardize')
    if capture:
        out.append(l)
print('\n'.join(out))
```

```
script: scripts/step03.py
exit code: 0   time: 0.07 s
--- stdout ---
def load(name, path=None):
    """(X, y, child) of one feature set: X (n x 27), y task 1..7, child names."""
    if path is None:
        path = next(p for p in ("movement_dev.npz", os.path.join(HERE, "movement_dev.npz"),
                                os.path.join(HERE, "data", "movement_dev.npz")) if os.path.exists(p))
    with np.load(path) as f:
        return f["X_" + name], f["y"], f["child"]


def standardize(A, B):
    """Both parts scaled with the mean and sd of A (the training part)."""
    mu, sd = A.mean(0), A.std(0, ddof=1)
    sd[~np.isfinite(sd) | (sd == 0)] = 1
    return np.ascontiguousarray((A - mu) / sd), np.ascontiguousarray((B - mu) / sd)


class RRandom:
    """set.seed(), runif() and sample() of R 3.6 and later."""

    def __init__(self, seed):
        x, v = seed & 0xFFFFFFFF, []
        for _ in range(50):
            x = (69069 * x + 1) & 0xFFFFFFFF
        for _ in range(625):
            x = (69069 * x + 1) & 0xFFFFFFFF
            v.append(x)
        self.rs = np.random.RandomState()
        self.rs.set_state(("MT19937", np.array(v[1:], np.uint32), 624))

    def runif(self, n):
        return self.rs.randint(0, 2 ** 32, size=n, dtype=np.uint32) * 2.3283064365386963e-10

    def below(self, n):
        """a random whole number 0..n-1"""
        bits = int(np.ceil(np.log2(n)))
        while True:
            v = 0
            for _ in range(0, bits + 1, 16):
                v = 65536 * v + int(self.runif(1)[0] * 65536)
            v &= (1 << bits) - 1
            if v < n:
   
... [99 characters cut] ...
dom(seed).shuffled(len(names)))}
    f = np.array([fold[c] for c in child])
    return [np.where(f == i)[0] for i in range(k)]


# the map ------------------------------------------------------------------------------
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

## run_python test two-pass clip idea on autocorr fold 0

```python
import numpy as np, time
import movement_lab
from movement_lab import vote_links

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    iqs = []
    for g in np.unique(gtr):
        m = gtr == g
        if m.sum() >= 2:
            iqs.append(np.subtract(*np.percentile(Ztr[m], [75, 25], axis=0)))
    if not iqs:
        return gtr, gte
    med_iqr = np.median(np.array(iqs), axis=0)
    med = np.median(Ztr, axis=0)
    lo, hi = med - 2 * med_iqr, med + 2 * med_iqr
    Ztr2 = np.clip(Ztr, lo, hi)
    Zte2 = np.clip(Zte, lo, hi)
    return vote_links(Ztr2, Zte2, seed, maps=30, size=8, passes=100)

X, y, child = movement_lab.load("autocorr")
te = movement_lab.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = movement_lab.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time() - t0, "groups", np.unique(gtr), np.unique(gte))
print("acc", movement_lab.hits(gtr, gte, y[tr], y[te]))
# also baseline on same fold
t0 = time.time()
gtr2, gte2 = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
print("baseline time", time.time()-t0, "acc", movement_lab.hits(gtr2, gte2, y[tr], y[te]))
```

```
script: scripts/step04.py
exit code: 0   time: 5.79 s
--- stdout ---
time 3.7833874225616455 groups [0 1 2 3 4 5 6] [0 1 2 3 4 5 6]
acc [ True  True  True  True  True False  True  True  True  True  True  True
  True False  True  True  True  True  True  True  True False  True  True
  True  True  True  True  True False  True  True  True  True  True  True
  True False  True  True  True  True  True  True  True False  True  True]
baseline time 1.9233250617980957 acc [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]

```

## run_python inspect clip bounds, baseline score on 2 sets seed 1

```python
import numpy as np, time
import movement_lab
from movement_lab import vote_links

def cluster2(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    iqs = []
    for g in np.unique(gtr):
        m = gtr == g
        if m.sum() >= 2:
            iqs.append(np.subtract(*np.percentile(Ztr[m], [75, 25], axis=0)))
    med_iqr = np.median(np.array(iqs), axis=0)
    med = np.median(Ztr, axis=0)
    lo, hi = med - 2 * med_iqr, med + 2 * med_iqr
    return vote_links(np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi), seed, maps=30, size=8, passes=100), (lo, hi)

def cluster1(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3), seed, maps=30, size=8, passes=100)

# inspect bounds on autocorr
X, y, child = movement_lab.load("autocorr")
te = movement_lab.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = movement_lab.standardize(X[tr], X[te])
_, (lo, hi) = cluster2(Ztr, Zte, 1)
print("bound lo range", lo.min(), lo.max(), "hi range", hi.min(), hi.max())
print("clipped frac tr", (np.clip(Ztr,-3,3)!=Ztr).mean())
Zc = np.clip(Ztr,-3,3)
print("clipped frac by tightened", (Zc < lo).mean() + (Zc > hi).mean())

t0=time.time()
r = movement_lab.score(cluster1, sets=("autocorr","spectr"), seeds=(1,))
print("baseline", r, time.time()-t0)
```

```
script: scripts/step05.py
exit code: 0   time: 20.22 s
--- stdout ---
bound lo range -2.3852158355479407 -0.570323133839617 hi range 0.30633328665071136 1.9302348372685938
clipped frac tr 0.0033757716049382714
clipped frac by tightened 0.2269483024691358
baseline {'autocorr': 0.8981481481481481, 'spectr': 0.9837962962962963, 'mean': 0.9409722222222222} 16.393234252929688

```

## run_python score two-pass clip idea on autocorr+spectr seed 1

```python
import numpy as np, time
import movement_lab
from movement_lab import vote_links

def cluster2(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    iqs = []
    for g in np.unique(gtr):
        m = gtr == g
        if m.sum() >= 2:
            iqs.append(np.subtract(*np.percentile(Ztr[m], [75, 25], axis=0)))
    med_iqr = np.median(np.array(iqs), axis=0)
    med = np.median(Ztr, axis=0)
    lo, hi = med - 2 * med_iqr, med + 2 * med_iqr
    return vote_links(np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi), seed, maps=30, size=8, passes=100)

t0=time.time()
r = movement_lab.score(cluster2, sets=("autocorr","spectr"), seeds=(1,))
print("two-pass", r, time.time()-t0)
```

```
script: scripts/step06.py
exit code: 0   time: 38.06 s
--- stdout ---
two-pass {'autocorr': 0.8148148148148148, 'spectr': 0.9791666666666666, 'mean': 0.8969907407407407} 37.98033404350281

```

## score two-pass: tighten clip to median +/- 2x median group IQR, rerun 30-map ensemble

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    # per-group per-feature IQR, median across groups
    iqs = []
    for g in np.unique(gtr):
        m = gtr == g
        if m.sum() >= 2:
            iqs.append(np.subtract(*np.percentile(Ztr[m], [75, 25], axis=0)))
    if not iqs:
        return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    med_iqr = np.median(np.array(iqs), axis=0)
    med = np.median(Ztr, axis=0)
    lo, hi = med - 2 * med_iqr, med + 2 * med_iqr
    Ztr2 = np.clip(Ztr, lo, hi)
    Zte2 = np.clip(Zte, lo, hi)
    return vote_links(Ztr2, Zte2, seed, maps=30, size=8, passes=100)
```

```
mean 0.8218, best so far 0.8944 on the same seeds: -0.0727 (standard error 0.0052; children better / worse: 1 / 52)
  rqa       0.5706  (-0.0671)
  autocorr  0.8079  (-0.0984)
  spectr    0.9757  (-0.0058)
  mix       0.8484  (-0.1296)
  tsfresh   0.9062  (-0.0625)
time 68.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the two-pass clip-tightening idea exactly as specified: run the 30-map/size-8 vote_links ensemble on ±3-clipped data, compute per-group per-feature IQRs from the resulting training groups, take the median across groups, re-clip Ztr and Zte to [overall median − 2×median IQR, +2×median IQR] per feature, and re-run the full ensemble on the tightened data.

Result (fixed scorer, 5 sets): mean 0.8218 vs current best 0.8944 (−0.0727, SE 0.0052); worse on every set (rqa −0.067, autocorr −0.098, spectr −0.006, mix −0.130, tsfresh −0.063) and worse on 51 of 52 children. A local check on autocorr+spectr, seed 1, agreed (−0.044), and I measured why.

Most likely reason (measured): the tightened per-feature bounds are far too narrow — they clip ~23% of training rows onto the boundary. Because the standardized features are heavy-tailed, each feature's median is off-center and 2× the median group IQR is much tighter than the fixed ±3 sd window, so the second pass squashes a quarter of the data onto the bounds and distorts the Manhattan distances the robust map and link voting depend on. The first pass's group structure therefore cannot produce useful bounds; the idea fails as specified.
