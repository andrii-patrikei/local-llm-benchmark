# Every map of round two has own units

Now one cut of the first votes fixes one set of units (A, w) for all 20 maps of the second round. Instead make 10 cuts of space(S, T), cut i with its own k-means seed and its own number of small groups (16, 20, 24, 28, 32, 36, 40 in turn), merge each to 7 groups and compute units(Ztr, groups_i) for each of them. Map number i of the unweighted votes is trained on Ztr @ A_i and map number i of the weighted votes on Ztr @ A_i * w_i; the new rows are transformed with the same A_i. The votes of the 10 maps are averaged and added to S and T with the same weight as now, everything after that stays.

Why: If the single cut puts two tasks into one group, or a part of the bench jumps into shuttle run, the difference between them is counted as scatter inside a group and all later maps are nearly blind for exactly this direction. Different cuts make different mistakes, so the average over their units keeps every direction that most cuts find useful, at no extra cost in maps.

## run_python own units for every map against one set of units, on seeds 3 to 5

```python
"""New second round against the old one on the folds of seeds 3 to 5: the starting groups and the
groups after the mixture. The old starting groups were stored while idea 109 was built."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import glob
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_110")
import method
import movement_lab as ml

OLD = "/home/claude/desks/opus/idea_109/store"
NEW = "/home/claude/desks/opus/idea_110/store"
START, LIMIT = time.time(), 98


def job(name):
    r = np.load("%s/%s" % (OLD, name), allow_pickle=True)[0]
    file = "%s/%s" % (NEW, name)
    if not os.path.exists(file):
        if time.time() - START > LIMIT:
            return None
        np.save(file, method.start(r["Ztr"], r["seed"]))
    lab = {"old": np.unique(r["a"], return_inverse=True)[1], "new": np.load(file)}
    out = {}
    for k, a in lab.items():
        p, q = method.finish(r["Ztr"], r["Zte"], a)
        out[k] = (ml.hits(a, a, r["ytr"], r["ytr"]).mean(), ml.hits(p, p, r["ytr"], r["ytr"]).mean(),
                  ml.hits(p, q, r["ytr"], r["yte"]).mean(), len(set(ml.name_groups(a, r["ytr"]))))
    return r["name"], r["seed"], out


if __name__ == "__main__":
    os.makedirs(NEW, exist_ok=True)
    names = sorted(os.path.basename(f) for f in glob.glob(OLD + "/*.npy"))
    names = [n for n in names if n.startswith(("rqa", "autocorr"))]
    names = sorted(names, key=lambda n: (n.split("_")[1], n.split("_")[2], n))      # both sets side by side
    names = [n for n in names if int(n.split("_")[1]) <= 5]
    with ProcessPoolExecutor(2) as pool:
        got = [g for g in pool.map(job, names, chunksize=1) if g]
    print("%.0f s, folds %d of %d" % (time.time() - START, len(got), len(names)))
    print("%-10s %-4s %s" % ("set", "", "start, training rows | after the mixture: training rows, new rows | tasks with an own group"))
    for s in ("rqa", "autocorr"):
        for k in ("old", "new"):
            v = np.array([g[2][k] for g in got if g[0] == s])
            print("%-10s %-4s %.4f | %.4f  %.4f | %.2f" % (s, k, *v.mean(0)))
        d = np.array([g[2]["new"][2] - g[2]["old"][2] for g in got if g[0] == s]) * 48
        print("%-10s new rows, change per fold: %+.2f rows, folds better %d, worse %d" % (s, d.mean(), (d > 0).sum(), (d < 0).sum()))

```

```
script: scripts/step01.py
exit code: 0   time: 99.66 s
--- stdout ---
99 s, folds 18 of 54
set             start, training rows | after the mixture: training rows, new rows | tasks with an own group
rqa        old  0.9361 | 0.9424  0.9398 | 7.00
rqa        new  0.9285 | 0.9369  0.9375 | 7.00
rqa        new rows, change per fold: -0.11 rows, folds better 0, worse 1
autocorr   old  0.9821 | 0.9803  0.9838 | 7.00
autocorr   new  0.9826 | 0.9803  0.9838 | 7.00
autocorr   new rows, change per fold: +0.00 rows, folds better 0, worse 0

```

## run_python same comparison, three starts of k-means per cut (faster)

```python
"""New second round against the old one on the folds of seeds 3 to 5: the starting groups and the
groups after the mixture. The old starting groups were stored while idea 109 was built."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import glob
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_110")
import method
import movement_lab as ml

OLD = "/home/claude/desks/opus/idea_109/store"
NEW = "/home/claude/desks/opus/idea_110/store3"
START, LIMIT = time.time(), 98


def job(name):
    r = np.load("%s/%s" % (OLD, name), allow_pickle=True)[0]
    file = "%s/%s" % (NEW, name)
    if not os.path.exists(file):
        if time.time() - START > LIMIT:
            return None
        np.save(file, method.start(r["Ztr"], r["seed"]))
    lab = {"old": np.unique(r["a"], return_inverse=True)[1], "new": np.load(file)}
    out = {}
    for k, a in lab.items():
        p, q = method.finish(r["Ztr"], r["Zte"], a)
        out[k] = (ml.hits(a, a, r["ytr"], r["ytr"]).mean(), ml.hits(p, p, r["ytr"], r["ytr"]).mean(),
                  ml.hits(p, q, r["ytr"], r["yte"]).mean(), len(set(ml.name_groups(a, r["ytr"]))))
    return r["name"], r["seed"], out


if __name__ == "__main__":
    os.makedirs(NEW, exist_ok=True)
    names = sorted(os.path.basename(f) for f in glob.glob(OLD + "/*.npy"))
    names = [n for n in names if n.startswith(("rqa", "autocorr"))]
    names = sorted(names, key=lambda n: (n.split("_")[1], n.split("_")[2], n))      # both sets side by side
    names = [n for n in names if int(n.split("_")[1]) <= 5]
    with ProcessPoolExecutor(2) as pool:
        got = [g for g in pool.map(job, names, chunksize=1) if g]
    print("%.0f s, folds %d of %d" % (time.time() - START, len(got), len(names)))
    print("%-10s %-4s %s" % ("set", "", "start, training rows | after the mixture: training rows, new rows | tasks with an own group"))
    for s in ("rqa", "autocorr"):
        for k in ("old", "new"):
            v = np.array([g[2][k] for g in got if g[0] == s])
            print("%-10s %-4s %.4f | %.4f  %.4f | %.2f" % (s, k, *v.mean(0)))
        d = np.array([g[2]["new"][2] - g[2]["old"][2] for g in got if g[0] == s]) * 48
        print("%-10s new rows, change per fold: %+.2f rows, folds better %d, worse %d" % (s, d.mean(), (d > 0).sum(), (d < 0).sum()))

```

```
script: scripts/step02.py
exit code: 0   time: 100.25 s
--- stdout ---
100 s, folds 24 of 54
set             start, training rows | after the mixture: training rows, new rows | tasks with an own group
rqa        old  0.9258 | 0.9334  0.9392 | 6.92
rqa        new  0.9299 | 0.9403  0.9479 | 7.00
rqa        new rows, change per fold: +0.42 rows, folds better 1, worse 0
autocorr   old  0.9813 | 0.9805  0.9826 | 7.00
autocorr   new  0.9816 | 0.9805  0.9826 | 7.00
autocorr   new rows, change per fold: +0.00 rows, folds better 0, worse 0

```

## run_python the same comparison, next folds

```python
"""New second round against the old one on the folds of seeds 3 to 5: the starting groups and the
groups after the mixture. The old starting groups were stored while idea 109 was built."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import glob
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_110")
import method
import movement_lab as ml

OLD = "/home/claude/desks/opus/idea_109/store"
NEW = "/home/claude/desks/opus/idea_110/store3"
START, LIMIT = time.time(), 98


def job(name):
    r = np.load("%s/%s" % (OLD, name), allow_pickle=True)[0]
    file = "%s/%s" % (NEW, name)
    if not os.path.exists(file):
        if time.time() - START > LIMIT:
            return None
        np.save(file, method.start(r["Ztr"], r["seed"]))
    lab = {"old": np.unique(r["a"], return_inverse=True)[1], "new": np.load(file)}
    out = {}
    for k, a in lab.items():
        p, q = method.finish(r["Ztr"], r["Zte"], a)
        out[k] = (ml.hits(a, a, r["ytr"], r["ytr"]).mean(), ml.hits(p, p, r["ytr"], r["ytr"]).mean(),
                  ml.hits(p, q, r["ytr"], r["yte"]).mean(), len(set(ml.name_groups(a, r["ytr"]))))
    return r["name"], r["seed"], out


if __name__ == "__main__":
    os.makedirs(NEW, exist_ok=True)
    names = sorted(os.path.basename(f) for f in glob.glob(OLD + "/*.npy"))
    names = [n for n in names if n.startswith(("rqa", "autocorr"))]
    names = sorted(names, key=lambda n: (n.split("_")[1], n.split("_")[2], n))      # both sets side by side
    names = [n for n in names if int(n.split("_")[1]) <= 5]
    with ProcessPoolExecutor(2) as pool:
        got = [g for g in pool.map(job, names, chunksize=1) if g]
    print("%.0f s, folds %d of %d" % (time.time() - START, len(got), len(names)))
    print("%-10s %-4s %s" % ("set", "", "start, training rows | after the mixture: training rows, new rows | tasks with an own group"))
    for s in ("rqa", "autocorr"):
        for k in ("old", "new"):
            v = np.array([g[2][k] for g in got if g[0] == s])
            print("%-10s %-4s %.4f | %.4f  %.4f | %.2f" % (s, k, *v.mean(0)))
        d = np.array([g[2]["new"][2] - g[2]["old"][2] for g in got if g[0] == s]) * 48
        print("%-10s new rows, change per fold: %+.2f rows, folds better %d, worse %d" % (s, d.mean(), (d > 0).sum(), (d < 0).sum()))

```

```
script: scripts/step03.py
exit code: 0   time: 97.7 s
--- stdout ---
98 s, folds 54 of 54
set             start, training rows | after the mixture: training rows, new rows | tasks with an own group
rqa        old  0.9301 | 0.9387  0.9375 | 6.96
rqa        new  0.9304 | 0.9416  0.9414 | 7.00
rqa        new rows, change per fold: +0.19 rows, folds better 1, worse 0
autocorr   old  0.9819 | 0.9803  0.9830 | 7.00
autocorr   new  0.9809 | 0.9802  0.9830 | 7.00
autocorr   new rows, change per fold: +0.00 rows, folds better 0, worse 0

```

## run_python the same comparison, last folds

```python
"""New second round against the old one on the folds of seeds 3 to 5: the starting groups and the
groups after the mixture. The old starting groups were stored while idea 109 was built."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import glob
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_110")
import method
import movement_lab as ml

OLD = "/home/claude/desks/opus/idea_109/store"
NEW = "/home/claude/desks/opus/idea_110/store3"
START, LIMIT = time.time(), 98


def job(name):
    r = np.load("%s/%s" % (OLD, name), allow_pickle=True)[0]
    file = "%s/%s" % (NEW, name)
    if not os.path.exists(file):
        if time.time() - START > LIMIT:
            return None
        np.save(file, method.start(r["Ztr"], r["seed"]))
    lab = {"old": np.unique(r["a"], return_inverse=True)[1], "new": np.load(file)}
    out = {}
    for k, a in lab.items():
        p, q = method.finish(r["Ztr"], r["Zte"], a)
        out[k] = (ml.hits(a, a, r["ytr"], r["ytr"]).mean(), ml.hits(p, p, r["ytr"], r["ytr"]).mean(),
                  ml.hits(p, q, r["ytr"], r["yte"]).mean(), len(set(ml.name_groups(a, r["ytr"]))))
    return r["name"], r["seed"], out


if __name__ == "__main__":
    os.makedirs(NEW, exist_ok=True)
    names = sorted(os.path.basename(f) for f in glob.glob(OLD + "/*.npy"))
    names = [n for n in names if n.startswith(("rqa", "autocorr"))]
    names = sorted(names, key=lambda n: (n.split("_")[1], n.split("_")[2], n))      # both sets side by side
    names = [n for n in names if int(n.split("_")[1]) <= 5]
    with ProcessPoolExecutor(2) as pool:
        got = [g for g in pool.map(job, names, chunksize=1) if g]
    print("%.0f s, folds %d of %d" % (time.time() - START, len(got), len(names)))
    print("%-10s %-4s %s" % ("set", "", "start, training rows | after the mixture: training rows, new rows | tasks with an own group"))
    for s in ("rqa", "autocorr"):
        for k in ("old", "new"):
            v = np.array([g[2][k] for g in got if g[0] == s])
            print("%-10s %-4s %.4f | %.4f  %.4f | %.2f" % (s, k, *v.mean(0)))
        d = np.array([g[2]["new"][2] - g[2]["old"][2] for g in got if g[0] == s]) * 48
        print("%-10s new rows, change per fold: %+.2f rows, folds better %d, worse %d" % (s, d.mean(), (d > 0).sum(), (d < 0).sum()))

```

```
script: scripts/step04.py
exit code: 0   time: 1.54 s
--- stdout ---
1 s, folds 54 of 54
set             start, training rows | after the mixture: training rows, new rows | tasks with an own group
rqa        old  0.9301 | 0.9387  0.9375 | 6.96
rqa        new  0.9304 | 0.9416  0.9414 | 7.00
rqa        new rows, change per fold: +0.19 rows, folds better 1, worse 0
autocorr   old  0.9819 | 0.9803  0.9830 | 7.00
autocorr   new  0.9809 | 0.9802  0.9830 | 7.00
autocorr   new rows, change per fold: +0.00 rows, folds better 0, worse 0

```

## score every map of the second round learns in the units of its own cut (ten cuts of the first votes), mixture as before

```python
"""Every map of the second round has its own units.

The first votes are cut ten times (other starts, 16 to 40 small groups, merged to seven). Each
of these cuts gives its own units, and in the second round map i learns in the units of cut i.
So a mistake of one cut can blind only one map (and its weighted twin) for a direction.
Everything after the votes stays: many cuts vote for seven groups, and a Gaussian mixture in
which every group has a scatter of its own starts from them and places the new rows."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20
RUNS, SCALES, STARTS = 28, (16, 20, 24, 28, 32, 36, 40), 3
OWN, ROUNDS, METRICS = 0.25, 15, 10


def vote(Z, seed, size=7, passes=200):
    """How much one map links two rows."""
    Z = np.ascontiguousarray(Z)
    W = train_map(Z, seed, size, passes=passes)
    a = dist(Z, W).argmin(1)
    C = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    return (C / d[:, None] / d)[np.ix_(a, a)]


def space(S, vectors=VECTORS):
    """The rows in the space of the leading vectors, all with length 1."""
    return unit_rows(top_vectors(S, vectors)[1])


def cut(U, seed, k=SMALL, starts=10):
    """k small groups of the rows."""
    return np.unique(kmeans(U, k, seed, starts=starts)[0], return_inverse=True)[1]     # no empty groups


def merge(Z, lab, k=GROUPS, ridge=0.1):
    """Joins the cheapest pair of groups of the rows Z until k are left. Returns the final
    group of every small group."""
    G = lab.max() + 1
    member = [[g] for g in range(G)]
    n = np.bincount(lab).astype(float)
    m = np.stack([Z[lab == g].mean(0) for g in range(G)])
    inside = (Z - m[lab]).T @ (Z - m[lab])                            # scatter inside all groups
    while len(n) > k:
        P = inside / (len(Z) - len(n))
        P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
        a, b = np.triu_indices(len(n), 1)
        e, h = m[a] - m[b], n[a] * n[b] / (n[a] + n[b])
        i = (h * (e @ np.linalg.inv(P) * e).sum(1)).argmin()
        a, b, e, h = a[i], b[i], e[i], h[i]
        inside = inside + h * np.outer(e, e)                          # scatter that the merge adds
        m[a], n[a] = (n[a] * m[a] + n[b] * m[b]) / (n[a] + n[b]), n[a] + n[b]
        m, n = np.delete(m, b, 0), np.delete(n, b)
        member[a] += member.pop(b)
    final = np.zeros(G, int)
    for g, small in enumerate(member):
        final[small] = g
    return final


def units(Z, lab, ridge=0.01):
    """(A, w): the columns of Z @ A are directions in units of the scatter inside the groups.
    r is the total scatter of a direction in these units, 1 - 1/r the share of it that lies
    between the groups, w the square root of this share."""
    m = np.stack([Z[lab == g].mean(0) for g in range(lab.max() + 1)])
    P = (Z - m[lab]).T @ (Z - m[lab]) / (len(Z) - len(m))
    v, V = np.linalg.eigh(P + ridge * np.trace(P) / len(P) * np.eye(len(P)))
    H = V / np.sqrt(v)
    r, R = np.linalg.eigh(H.T @ np.cov(Z.T) @ H)
    return H @ R, np.sqrt(np.maximum(0, 1 - 1 / np.maximum(r, 1e-9)))


def second_round(Z, seed, maps=20, metrics=METRICS):
    """Votes of all maps (every map of the second round in the units of its own cut), and the
    rows in the units of one more cut, for the merging that follows."""
    S = sum(vote(Z, 1000 * seed + i) for i in range(maps)) / maps
    U = space(S)
    for i in range(metrics):
        a = cut(U, 1000 * seed + i, SCALES[i % len(SCALES)], STARTS)
        A, w = units(Z, merge(Z, a)[a])
        S = S + (vote(Z @ A, 1000 * seed + i) + vote(Z @ A * w, 1000 * seed + i)) / metrics
    a = cut(U, seed)
    return S, Z @ units(Z, merge(Z, a)[a])[0]


def many_cuts(U, Y, seed, runs=RUNS, scales=SCALES, starts=STARTS):
    """Groups of the rows in every run (runs x rows)."""
    small = [cut(U, 1000 * seed + r, scales[r % len(scales)], starts) for r in range(runs)]
    return np.stack([merge(Y, a)[a] for a in small])


def agree(A):
    """One group per row from many runs: names from the run that agrees best with the others,
    then the most frequent group."""
    same = np.stack([(a[:, None] == a).ravel() for a in A]).astype(np.float32)
    alike = same @ same.T + (1 - same) @ (1 - same).T                 # pairs that two runs treat alike
    ref = A[alike.sum(1).argmax()]
    count = np.zeros((len(ref), GROUPS))
    for p in A:
        shared = np.zeros((GROUPS, GROUPS))
        np.add.at(shared, (p, ref), 1)
        count[np.arange(len(p)), shared.argmax(1)[p]] += 1
    return count.argmax(1)


def widths(Y, P, own=OWN):
    """Rows, mean and scatter of every group; P: probabilities of the rows (rows x groups)."""
    n = P.sum(0)
    m = P.T @ Y / n[:, None]
    O = np.stack([(P[:, [g]] * (Y - m[g])).T @ (Y - m[g]) / n[g] for g in range(len(n))])
    return n, m, own * O + (1 - own) * (n[:, None, None] * O).sum(0) / n.sum()


def density(Y, n, m, C, P=None, own=OWN):
    """Log of share times density of every row in every group. With P (Y are the training rows
    and P their probabilities) every row is taken out of the mean and the scatter first."""
    out = np.empty((len(Y), len(n)))
    for g in range(len(n)):
        E = Y - m[g]
        q, size, s = (E @ np.linalg.inv(C[g]) * E).sum(1), np.linalg.slogdet(C[g])[1], n[g]
        if P is not None:
            s = np.maximum(n[g] - P[:, g], 1)
            c = P[:, g] * (own / n[g] + (1 - own) / n.sum())          # weight of the row in the scatter
            c = 1 - np.minimum(c * q, 0.9)
            q, size = (n[g] / s) ** 2 * q / c, size + np.log(c)
        out[:, g] = np.log(s) - 0.5 * size - 0.5 * q
    return out


def mixture(Y, lab, rounds=ROUNDS):
    """The mixture that starts from the groups lab. Returns the groups of the rows and the
    rows, mean and scatter of every group."""
    P = np.eye(lab.max() + 1)[lab]
    for _ in range(rounds):
        L = density(Y, *widths(Y, P), P)
        P = np.exp(L - L.max(1, keepdims=True))
        P = P[:, P.sum(0) > 1]                                        # a group without rows is dropped
        P /= P.sum(1, keepdims=True)
    model = widths(Y, P)
    return density(Y, *model, P).argmax(1), model


def start(Z, seed):
    """The voted groups of the training rows."""
    S, Y = second_round(Z, seed)
    return np.unique(agree(many_cuts(space(S), Y, seed)), return_inverse=True)[1]


def finish(Ztr, Zte, lab):
    """Groups of the training rows and the new rows from the mixture that starts from lab."""
    A = units(Ztr, lab)[0]
    groups, model = mixture(Ztr @ A, lab)
    return groups, density(Zte @ A, *model).argmax(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return finish(Ztr, Zte, start(Ztr, seed))

```

```
mean 0.9606, best so far 0.9612 on the same seeds: -0.0006 (standard error 0.0006; children better / worse: 1 / 3)
  rqa       0.9398  (-0.0006)
  autocorr  0.9815  (-0.0006)
time 73.4 s. Score calls left: 2.
```

## run_python diagnosis: what holds the mixture back when better units do not change the end

```python
"""Diagnosis only: better units do not change the end, so what holds the mixture back? Room of the
density rule with known labels, and how far the mixture drifts when it starts from the true tasks,
for other forms of the 27 values and for softer probabilities."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import glob
import sys

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_110")
import method
import movement_lab as ml

OLD = "/home/claude/desks/opus/idea_109/store"
rows = [np.load(f, allow_pickle=True)[0] for f in sorted(glob.glob(OLD + "/*.npy"))]
rows = [r for r in rows if r["name"] in ("rqa", "autocorr") and r["seed"] <= 5]
data = {n: ml.load(n) for n in ("rqa", "autocorr")}


def alone(Z):
    """Every value compared with the OTHER segments of the child: the bound of a z value goes away."""
    r2 = np.minimum((Z * 0.9367) ** 2 * 8 / 7, 6.6)
    return Z * np.sqrt(6 / (7 - r2))


FORM = {
    "limit 2 (now)": lambda Z: np.clip(Z, -2, 2),
    "no limit": lambda Z: Z,
    "power 1.25": lambda Z: np.sign(Z) * np.abs(Z) ** 1.25,
    "power 1.5": lambda Z: np.sign(Z) * np.abs(Z) ** 1.5,
    "power 2": lambda Z: np.sign(Z) * np.abs(Z) ** 2,
    "without itself": alone,
}


def run(Z, V, lab, rounds, own=0.25, heat=1.0):
    A = method.units(Z, lab)[0]
    Y, B = Z @ A, V @ A
    P = np.eye(7)[lab]
    for _ in range(rounds):
        L = method.density(Y, *method.widths(Y, P, own), P, own) / heat
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
    M = method.widths(Y, P, own)
    return method.density(Y, *M, P, own).argmax(1), method.density(B, *M).argmax(1)


def show(title, f):
    m = {}
    for r in rows:
        a, b = f(r)
        m.setdefault(r["name"], []).append(ml.hits(a, b, r["ytr"], r["yte"]).mean())
    print("%-46s rqa %.4f  autocorr %.4f" % (title, np.mean(m["rqa"]), np.mean(m["autocorr"])))


for k, g in FORM.items():
    def both(r):
        X = data[r["name"]][0]
        Z, V = ml.standardize(X[r["tr"]], X[r["te"]])
        return g(Z), g(V)
    show(k + ", labels known", lambda r: run(*both(r), r["ytr"] - 1, 0))
    show(k + ", mixture from the true tasks", lambda r: run(*both(r), r["ytr"] - 1, 15))
for heat in (2.0, 4.0, 8.0):
    show("limit 2, heat %.0f, mixture from the true tasks" % heat, lambda r: run(r["Ztr"], r["Zte"], r["ytr"] - 1, 15, heat=heat))

```

```
script: scripts/step05.py
exit code: 0   time: 7.25 s
--- stdout ---
limit 2 (now), labels known                    rqa 0.9545  autocorr 0.9846
limit 2 (now), mixture from the true tasks     rqa 0.9414  autocorr 0.9830
no limit, labels known                         rqa 0.9630  autocorr 0.9838
no limit, mixture from the true tasks          rqa 0.9429  autocorr 0.9838
power 1.25, labels known                       rqa 0.9568  autocorr 0.9799
power 1.25, mixture from the true tasks        rqa 0.9367  autocorr 0.9753
power 1.5, labels known                        rqa 0.9498  autocorr 0.9761
power 1.5, mixture from the true tasks         rqa 0.9236  autocorr 0.9707
power 2, labels known                          rqa 0.9174  autocorr 0.9738
power 2, mixture from the true tasks           rqa 0.7971  autocorr 0.9205
without itself, labels known                   rqa 0.9375  autocorr 0.9846
without itself, mixture from the true tasks    rqa 0.9105  autocorr 0.9776
limit 2, heat 2, mixture from the true tasks   rqa 0.9414  autocorr 0.9830
limit 2, heat 4, mixture from the true tasks   rqa 0.5810  autocorr 0.5617
limit 2, heat 8, mixture from the true tasks   rqa 0.3333  autocorr 0.3657

```

## Summary

```
Built as written: ten cuts of the first votes (16 to 40 small groups, three starts of k-means each), ten sets of units, map i of the second round and its weighted twin learn in the units of cut i; the rest is the current best. Score: 0.9606 against 0.9612, -0.0006 (children better / worse 1 / 3), rqa -0.0006, autocorr -0.0006. So no gain, no loss. Reason (tested on seeds 3 to 5): the starting groups are as good as before (training rows 0.930 in rqa, 0.981 in autocorr) and the Gaussian mixture at the end runs into the same end point: in 53 of 54 folds the new rows get exactly the same groups. Only in one fold, where the single cut had put two tasks into one group, the own units repaired it (rqa 0.9414 against 0.9375 on these seeds). The start of the mixture is no longer a place to win. What holds the method back is the mixture itself: started from the TRUE tasks it drifts away from them and ends at 0.941 in rqa and 0.983 in autocorr, almost where we are, although the same rule with known labels gets 0.955 and 0.985. Two other things that were checked with known labels only: values without the limit of 2 sd are better for the density rule (rqa 0.963), stretching them further (powers of 1.25 to 2, comparing with the other segments only) is worse, and flatter probabilities (dividing the log density by 2) change nothing, by 4 the groups collapse.
```

