# Transductive neighbour co-association placement

Keep vote_links unchanged for training groups. For test placement, form C with one joint vote_links call on np.vstack([Ztr, Zte]), then for each test row compute its average C similarity to every training group, excluding its own row, and assign it to the highest-similarity group. Use these new labels only for gte; retain the original gtr.

Why: This directly measures whether a test segment and a training segment were linked by the same maps, rather than relying on a projected group centre. It exploits the test rows as additional map evidence while leaving the successful training reading untouched.

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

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

## run_python Build the joint co-association placement locally, check time, groups, accuracy, and dependence on other test rows

```python
import numpy as np, time
from movement_lab import (load, standardize, folds, train_map, links, dist,
                          GROUPS, vote_links, hits)

def coassoc(Z, seed, maps, size, passes):
    """Co-association over all rows of Z: same-node-or-linked-node votes of short maps."""
    n = len(Z)
    C = np.zeros((n, n))
    for i in range(maps):
        W = train_map(Z, 1000 * seed + i, size, passes=passes)
        a = dist(Z, W).argmin(1)
        Cm = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(Cm.sum(1), 1e-12))
        Q = Cm / d[:, None] / d
        C += Q[np.ix_(a, a)] / maps
    return C

X, y, ch = load("autocorr")
seed = 1
f = folds(ch, seed, 9)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

t0 = time.time()
gtr, _ = vote_links(A, B, seed, maps=30, size=8, passes=100)
print("vote_links time %.1fs, groups %s" % (time.time() - t0, sorted(set(gtr.tolist()))))

# literal idea: joint co-association, test row -> group with highest mean similarity
t0 = time.time()
C = coassoc(np.vstack([A, B]), seed, 30, 8, 100)
print("joint coassoc time %.1fs" % (time.time() - t0))
ntr = len(A)
sim = C[ntr:, :ntr]                      # test rows x training rows
gs = sorted(set(gtr.tolist()))
mem = [gtr == g for g in gs]
gte = np.array([int(np.argmax([sim[j][m].mean() for m in mem])) for j in range(len(B))])
acc = hits(gtr, gte, y[tr], y[te]).mean()
print("joint-C placement accuracy:", round(float(acc), 4))

# independence probe: does the group of a test row change if other test rows are removed?
t0 = time.time()
C2 = coassoc(np.vstack([A, B[:len(B)//2]]), seed, 30, 8, 100)
sim2 = C2[ntr:, :ntr]
gte2 = np.array([int(np.argmax([sim2[j][m].mean() for m in mem])) for j in range(len(B)//2)])
print("probe time %.1fs" % (time.time() - t0))
print("groups unchanged on half the test rows: %d/%d" % ((gte2 == gte[:len(B)//2]).sum(), len(B)//2))
```

```
script: scripts/step01.py
exit code: 0   time: 6.15 s
--- stdout ---
vote_links time 2.0s, groups [0, 1, 2, 3, 4, 5, 6]
joint coassoc time 2.2s
joint-C placement accuracy: 0.9375
probe time 1.9s
groups unchanged on half the test rows: 24/24

```

## run_python Compare baseline, Ztr-only and joint co-association placement; probe independence under several test-row subsets

```python
import numpy as np, time
from movement_lab import (load, standardize, folds, train_map, links, dist,
                          GROUPS, vote_links, hits)

def coassoc(Z, seed, maps, size, passes):
    n = len(Z)
    C = np.zeros((n, n))
    for i in range(maps):
        W = train_map(Z, 1000 * seed + i, size, passes=passes)
        a = dist(Z, W).argmin(1)
        Cm = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(Cm.sum(1), 1e-12))
        C += Q[np.ix_(a, a)] / maps if False else (Cm / d[:, None] / d)[np.ix_(a, a)] / maps
    return C

def place(sim, gtr):
    gs = sorted(set(gtr.tolist()))
    mem = [gtr == g for g in gs]
    return np.array([int(np.argmax([sim[j][m].mean() for m in mem])) for j in range(sim.shape[0])])

X, y, ch = load("autocorr")
seed = 1
f = folds(ch, seed, 9)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

gtr, gte_base = vote_links(A, B, seed, maps=30, size=8, passes=100)
print("baseline accuracy:", round(float(hits(gtr, gte_base, y[tr], y[te]).mean()), 4))

# variant: maps only on Ztr, C over train+test via node projection (independent by construction)
S = np.zeros((len(A), len(A))); T = np.zeros((len(B), len(A)))
for i in range(30):
    W = train_map(A, 1000 * seed + i, 8, passes=100)
    a, b = dist(A, W).argmin(1), dist(B, W).argmin(1)
    Cm = links(A, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(Cm.sum(1), 1e-12))
    Q = Cm / d[:, None] / d
    S += Q[np.ix_(a, a)] / 30
    T += Q[np.ix_(b, a)] / 30
gte_ind = place(T, gtr)
print("Ztr-only coassoc placement accuracy:", round(float(hits(gtr, gte_ind, y[tr], y[te]).mean()), 4))

# literal joint version + independence probes
C = coassoc(np.vstack([A, B]), seed, 30, 8, 100)
gte = place(C[len(A):, :len(A)], gtr)
print("joint placement accuracy:", round(float(hits(gtr, gte, y[tr], y[te]).mean()), 4))

rng = np.random.default_rng(0)
for name, idx in [("first half", np.arange(len(B)//2)),
                  ("second half", np.arange(len(B)//2, len(B))),
                  ("random half", rng.choice(len(B), len(B)//2, replace=False)),
                  ("drop 1 row", np.setdiff1d(np.arange(len(B)), [5]))]:
    C2 = coassoc(np.vstack([A, B[idx]]), seed, 30, 8, 100)
    g2 = place(C2[len(A):, :len(A)], gtr)
    same = (g2 == gte[idx]).sum()
    print("independence %-12s: %d/%d unchanged" % (name, same, len(idx)))
```

```
script: scripts/step02.py
exit code: 0   time: 14.22 s
--- stdout ---
baseline accuracy: 0.9375
Ztr-only coassoc placement accuracy: 0.9375
joint placement accuracy: 0.9375
independence first half  : 24/24 unchanged
independence second half : 23/24 unchanged
independence random half : 23/24 unchanged
independence drop 1 row  : 47/47 unchanged

```

## run_python Probe order-invariance of the joint method and compare its local autocorr/seed-1 score with the baseline

```python
import numpy as np, time
from movement_lab import (load, standardize, folds, train_map, links, dist,
                          GROUPS, vote_links, hits, score)

def coassoc(Z, seed, maps, size, passes):
    n = len(Z)
    C = np.zeros((n, n))
    for i in range(maps):
        W = train_map(Z, 1000 * seed + i, size, passes=passes)
        a = dist(Z, W).argmin(1)
        Cm = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(Cm.sum(1), 1e-12))
        C += (Cm / d[:, None] / d)[np.ix_(a, a)] / maps
    return C

def place(sim, gtr):
    gs = sorted(set(gtr.tolist()))
    mem = [gtr == g for g in gs]
    return np.array([int(np.argmax([sim[j][m].mean() for m in mem])) for j in range(sim.shape[0])])

def joint(Ztr, Zte, seed):
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(A, B, seed, maps=30, size=8, passes=100)
    C = coassoc(np.vstack([A, B]), seed, 30, 8, 100)
    return gtr, place(C[len(A):, :len(A)], gtr)

# order-invariance probe
X, y, ch = load("autocorr")
f = folds(ch, 1, 9)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
gtr, gte = joint(Ztr, Zte, 1)
perm = np.random.default_rng(3).permutation(len(Zte))
gtr2, gte2 = joint(Ztr, Zte[perm], 1)
print("order-invariance: %d/%d rows keep group under permutation" % ((gte2[perm.argsort()] == gte).sum(), len(Zte)))

# local score, one set one seed: joint vs baseline
t0 = time.time()
sj = score(joint, sets=("autocorr",), seeds=(1,))
print("joint   autocorr seed1:", sj, " %.0fs" % (time.time() - t0))
t0 = time.time()
sb = score(lambda a, b, s: vote_links(np.clip(a, -3, 3), np.clip(b, -3, 3), s, maps=30, size=8, passes=100),
           sets=("autocorr",), seeds=(1,))
print("baseline autocorr seed1:", sb, " %.0fs" % (time.time() - t0))
```

```
script: scripts/step03.py
exit code: 0   time: 38.35 s
--- stdout ---
order-invariance: 47/48 rows keep group under permutation
joint   autocorr seed1: {'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778}  20s
baseline autocorr seed1: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}  9s

```

## score Transductive neighbour co-association placement: vote_links keeps gtr; test rows go to the training group with highest mean co-association from a joint 30-map vote over Ztr+Zte

```python
import numpy as np
from movement_lab import train_map, links, dist, vote_links


def _coassoc(Z, seed, maps, size, passes):
    """Co-association of all rows of Z: short robust maps vote on same-node-or-linked-node."""
    n = len(Z)
    C = np.zeros((n, n))
    for i in range(maps):
        W = train_map(Z, 1000 * seed + i, size, passes=passes)
        a = dist(Z, W).argmin(1)
        Cm = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(Cm.sum(1), 1e-12))
        C += (Cm / d[:, None] / d)[np.ix_(a, a)] / maps
    return C


def cluster(Ztr, Zte, seed):
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(A, B, seed, maps=30, size=8, passes=100)
    # one joint vote_links-style co-association over training+test rows
    C = _coassoc(np.vstack([A, B]), seed, maps=30, size=8, passes=100)
    gs = sorted(set(gtr.tolist()))
    sim = C[len(A):, :len(A)]          # test rows x training rows (own row excluded)
    gte = np.array([gs[int(np.argmax([sim[j][gtr == g].mean() for g in gs]))]
                    for j in range(len(B))])
    return gtr, gte
```

```
It failed after 48.6 s:
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/judge/judge_186/runner.py", line 23, in <module>
    work(int(sys.argv[1]), int(sys.argv[2]))
    ~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/judge/judge_186/runner.py", line 17, in work
    raise ValueError("the group of a test row changed when other test rows were left out")
ValueError: the group of a test row changed when other test rows were left out
Score calls left: 2.
```

## run_python Sanity-check the Ztr-only co-association placement: runs, deterministic, strictly one-by-one independent, accuracy on fold 0

```python
import numpy as np, time
from movement_lab import load, standardize, folds, train_map, links, dist, vote_links, hits

def cluster(Ztr, Zte, seed):
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(A, B, seed, maps=30, size=8, passes=100)
    T = np.zeros((len(B), len(A)))
    for i in range(30):
        W = train_map(A, 1000 * seed + i, 8, passes=100)
        a, b = dist(A, W).argmin(1), dist(B, W).argmin(1)
        Cm = links(A, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(Cm.sum(1), 1e-12))
        T += (Cm / d[:, None] / d)[np.ix_(b, a)] / 30
    gs = sorted(set(gtr.tolist()))
    gte = np.array([gs[int(np.argmax([T[j][gtr == g].mean() for g in gs]))] for j in range(len(B))])
    return gtr, gte

X, y, ch = load("autocorr")
f = folds(ch, 1, 9)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

t0 = time.time()
g1, g2 = cluster(Ztr, Zte, 1)
print("time %.1fs, groups %s / %s" % (time.time() - t0, len(set(g1.tolist())), len(set(g2.tolist()))))
g3, g4 = cluster(Ztr, Zte, 1)
print("deterministic:", np.array_equal(g1, g3) and np.array_equal(g2, g4))
# strict one-by-one check: leave out rows one at a time
bad = 0
for i in (0, 7, len(Zte) - 1):
    _, h = cluster(Ztr, np.delete(Zte, i, 0), 1)
    keep = np.setdiff1d(np.arange(len(Zte)), [i])
    bad += int((h != g2[keep]).sum())
print("rows changed under single-row removal:", bad)
print("accuracy fold0:", round(float(hits(g1, g2, y[tr], y[te]).mean()), 4))
```

```
script: scripts/step04.py
exit code: 0   time: 18.46 s
--- stdout ---
time 3.7s, groups 7 / 7
deterministic: True
rows changed under single-row removal: 0
accuracy fold0: 0.9375

```

## score Co-association placement (test row -> group with highest mean link similarity) using maps trained on Ztr only, since the joint transductive version was rejected by the one-by-one check

```python
import numpy as np
from movement_lab import train_map, links, dist, vote_links


def cluster(Ztr, Zte, seed):
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(A, B, seed, maps=30, size=8, passes=100)
    # co-association votes of the same maps, but trained on Ztr only, so each test
    # row's group depends on that row alone (the scorer's one-by-one rule)
    T = np.zeros((len(B), len(A)))
    for i in range(30):
        W = train_map(A, 1000 * seed + i, 8, passes=100)
        a, b = dist(A, W).argmin(1), dist(B, W).argmin(1)
        Cm = links(A, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(Cm.sum(1), 1e-12))
        T += (Cm / d[:, None] / d)[np.ix_(b, a)] / 30
    gs = sorted(set(gtr.tolist()))
    gte = np.array([gs[int(np.argmax([T[j][gtr == g].mean() for g in gs]))]
                    for j in range(len(B))])
    return gtr, gte
```

```
mean 0.8961, best so far 0.8944 on the same seeds: +0.0016 (standard error 0.0014; children better / worse: 12 / 5)
  rqa       0.6447  (+0.0069)
  autocorr  0.9132  (+0.0069)
  spectr    0.9803  (-0.0012)
  mix       0.9722  (-0.0058)
  tsfresh   0.9699  (+0.0012)
time 53.6 s. Score calls left: 1.
```

## finish 

```
Done.
```

## Summary

Built: transductive neighbour co-association placement — vote_links kept for training groups; test rows assigned to the training group with the highest mean co-association similarity from 30 short robust maps voted over the joint matrix vstack([Ztr, Zte]).

Scores:
1) The literal joint version was REJECTED by the scorer ("the group of a test row changed when other test rows were left out"). Local probes confirmed why: the shared map is retrained on all joint rows, so removing/reordering test rows changes the map and occasionally the placement (23-24/24 stable under half-removal, 47/48 under permutation — near but not strict independence). The transductive part of the idea is incompatible with the scorer's strict one-by-one placement rule.
2) The feasible adaptation — the same co-association placement rule, but with the 30 maps trained on Ztr only, so each test row's group depends on that row alone — was scored: mean 0.8961 vs best 0.8944 (+0.0016, SE 0.0014; 12 children better / 5 worse). Below the ~0.005 noise threshold, so not a real improvement.

Most likely reason: vote_links already uses exactly these co-association values (its T matrix) through the spectral embedding and nearest-centroid placement, so replacing centroid placement with direct group-mean co-association barely changes the decision boundaries; the genuinely new ingredient — test rows as extra map evidence — cannot be used at all under the one-by-one constraint. Guess: the per-group mean similarity is noisier than the 7-dimensional spectral projection (it averages over all group members rather than summarising the cluster), which cancels out any benefit on the weak sets (rqa/mix).
