# Capacity-constrained spectral reading

After vote_links returns gtr and gte, repair both labelings with capacitated group assignment. Using Manhattan distances to each group's clipped training-row medoid, move rows between groups whenever this lowers total distance and yields six groups of 54 training rows and one group of 108; choose the doubled group as the initially largest group. Apply the analogous capacities to test rows, scaled by the train/test ratio, using the same distance matrix.

Why: Every child contributes each task once except crawling twice, so unconstrained spectral groups can have implausible sizes and split or merge tasks. Capacity repair uses this known design without labels and also regularizes test placement.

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

## run_python Time vote_links and test the capacity repair variants on autocorr, one fold

```python
import time
import numpy as np
import movement_lab as ml
from movement_lab import vote_links

def medoid_of(rows, Z):
    A = Z[rows]
    d = np.abs(A[:, None] - A[None, :]).sum(2).sum(1)
    return A[d.argmin()]

def balance(D, caps, lab):
    n, k = D.shape
    cnt = np.bincount(lab, minlength=k).astype(int)
    while True:
        over = np.where(cnt > caps)[0]
        if len(over) == 0:
            return lab
        avail = np.where(cnt < caps)[0]
        rows = np.where(np.isin(lab, over))[0]
        C = D[np.ix_(rows, avail)] - D[rows, lab[rows]][:, None]
        i, h = np.unravel_index(int(np.argmin(C)), C.shape)
        old = lab[rows[i]]; lab[rows[i]] = avail[h]
        cnt[old] -= 1; cnt[avail[h]] += 1

def repair(Z, lab, caps, iters=4):
    n, k = len(Z), len(caps)
    prev_lab = None; prev_med = None
    for it in range(iters):
        med = np.zeros((k, Z.shape[1]))
        for g in range(k):
            rows = np.where(lab == g)[0]
            if len(rows) == 0:
                med[g] = prev_med[g] if prev_med is not None else Z.mean(0)
            else:
                med[g] = medoid_of(rows, Z)
        D = np.abs(Z[:, None, :] - med[None]).sum(2)
        lab = balance(D, caps, D.argmin(1))
        if it > 0 and np.array_equal(lab, prev_lab):
            break
        prev_lab = lab.copy(); prev_med = med
    return lab, med

def caps_of(n, big):
    small = n // 8 if n % 8 == 0 else n // 7
    caps = np.full(7, small); caps[big] = n - 6 * small
    return caps

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, 9)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
A = np.clip(Ztr, -3, 3); B = np.clip(Zte, -3, 3)

t0 = time.time()
gtr, gte = vote_links(A, B, 1, maps=30, size=8, passes=100)
print("vote time %.1fs" % (time.time() - t0))
print("base counts", np.bincount(gtr, minlength=7), "acc %.3f" % ml.hits(gtr, gte, y[tr], y[te]).mean())

big = int(np.bincount(gtr, minlength=7).argmax())
caps = caps_of(len(A), big)
print("big", big, "caps", caps)
t0 = time.time()
gtr2, med = repair(A, gtr, caps)
print("repair time %.1fs" % (time.time() - t0), "counts", np.bincount(gtr2, minlength=7))
Dte = np.abs(B[:, None, :] - med[None]).sum(2)
gte1 = Dte.argmin(1)
print("V1 (test=nearest medoid) acc %.3f" % ml.hits(gtr2, gte1, y[tr], y[te]).mean())
print("V2 (test=vote_links)    acc %.3f" % ml.hits(gtr2, gte, y[tr], y[te]).mean())

```

```
script: scripts/step01.py
exit code: 0   time: 2.41 s
--- stdout ---
vote time 2.3s
base counts [80 56 54 49 45 38 62] acc 0.938
big 0 caps [96 48 48 48 48 48 48]
repair time 0.0s counts [96 48 48 48 48 48 48]
V1 (test=nearest medoid) acc 0.854
V2 (test=vote_links)    acc 0.938

```

## run_python Diagnose medoid vs embedding test assignment and training purity across folds

```python
import time
import numpy as np
import movement_lab as ml
from movement_lab import vote_links

def medoid_of(rows, Z):
    A = Z[rows]
    d = np.abs(A[:, None] - A[None, :]).sum(2).sum(1)
    return A[d.argmin()]

def balance(D, caps, lab):
    cnt = np.bincount(lab, minlength=len(caps)).astype(int)
    while True:
        over = np.where(cnt > caps)[0]
        if len(over) == 0:
            return lab
        avail = np.where(cnt < caps)[0]
        rows = np.where(np.isin(lab, over))[0]
        C = D[np.ix_(rows, avail)] - D[rows, lab[rows]][:, None]
        i, h = np.unravel_index(int(np.argmin(C)), C.shape)
        old = lab[rows[i]]; lab[rows[i]] = avail[h]
        cnt[old] -= 1; cnt[avail[h]] += 1

def repair(Z, lab, caps, iters=4):
    k = len(caps); prev_lab = None; prev_med = None
    for it in range(iters):
        med = np.zeros((k, Z.shape[1]))
        for g in range(k):
            rows = np.where(lab == g)[0]
            if len(rows) == 0:
                med[g] = prev_med[g] if prev_med is not None else Z.mean(0)
            else:
                med[g] = medoid_of(rows, Z)
        D = np.abs(Z[:, None, :] - med[None]).sum(2)
        lab = balance(D, caps, D.argmin(1))
        if it > 0 and np.array_equal(lab, prev_lab):
            break
        prev_lab = lab.copy(); prev_med = med
    return lab, med

def purity(lab, y):
    # fraction of training rows whose group's majority task equals their task
    T = np.zeros((8, 8), int)
    np.add.at(T, (lab, y), 1)
    name = T[:, 1:].argmax(1) + 1
    return (name[lab] == y).mean()

def caps_of(n, big):
    small = n // 8
    caps = np.full(7, small); caps[big] = n - 6 * small
    return caps

for seed in (1, 2):
    for fold in (0, 1):
        X, y, child = ml.load("autocorr")
        folds = ml.folds(child, seed, 9)
        te = folds[fold]; tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        A = np.clip(Ztr, -3, 3); B = np.clip(Zte, -3, 3)
        gtr, gte = vote_links(A, B, seed, maps=30, size=8, passes=100)
        base_acc = ml.hits(gtr, gte, y[tr], y[te]).mean()
        big = int(np.bincount(gtr, minlength=7).argmax())
        caps = caps_of(len(A), big)
        gtr2, med2 = repair(A, gtr, caps)
        Dte = np.abs(B[:, None, :] - med2[None]).sum(2)
        # base-group medoids, nearest test
        med1 = np.stack([medoid_of(np.where(gtr == g)[0], A) if (gtr == g).any() else A.mean(0) for g in range(7)])
        Dte1 = np.abs(B[:, None, :] - med1[None]).sum(2)
        print(f"seed{seed} f{fold}: base {base_acc:.3f} | repaired-train-medoid-test {ml.hits(gtr2, Dte.argmin(1), y[tr], y[te]).mean():.3f}"
              f" | base-medoid-test {ml.hits(gtr, Dte1.argmin(1), y[tr], y[te]).mean():.3f}"
              f" | purity base {purity(gtr, y[tr]):.3f} rep {purity(gtr2, y[tr]):.3f}")

```

```
script: scripts/step02.py
exit code: 0   time: 7.83 s
--- stdout ---
seed1 f0: base 0.938 | repaired-train-medoid-test 0.854 | base-medoid-test 0.854 | purity base 0.893 rep 0.891
seed1 f1: base 0.938 | repaired-train-medoid-test 0.917 | base-medoid-test 0.896 | purity base 0.893 rep 0.911
seed2 f0: base 0.979 | repaired-train-medoid-test 0.958 | base-medoid-test 0.938 | purity base 0.896 rep 0.896
seed2 f1: base 0.812 | repaired-train-medoid-test 0.771 | base-medoid-test 0.771 | purity base 0.909 rep 0.935

```

## run_python Compare base vs embedding-capacitated and feature-repair+embedding variants on autocorr and rqa

```python
import numpy as np
import movement_lab as ml
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, GROUPS

def vote_expose(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """Copy of vote_links that also returns the embeddings."""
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
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, centres, unit_rows(U), V

def balance(D, caps, lab):
    cnt = np.bincount(lab, minlength=len(caps)).astype(int)
    while True:
        over = np.where(cnt > caps)[0]
        if len(over) == 0:
            return lab
        avail = np.where(cnt < caps)[0]
        rows = np.where(np.isin(lab, over))[0]
        C = D[np.ix_(rows, avail)] - D[rows, lab[rows]][:, None]
        i, h = np.unravel_index(int(np.argmin(C)), C.shape)
        old = lab[rows[i]]; lab[rows[i]] = avail[h]
        cnt[old] -= 1; cnt[avail[h]] += 1

def cap_kmeans_emb(U, caps, seed, iters=6):
    """Capacity-constrained k-means in the embedding space (Euclidean)."""
    lab, _ = kmeans(U, len(caps), seed)
    C = None
    for it in range(iters):
        D = ((U[:, None] - (C if C is not None else U[lab].mean(0)[None] * 0 + np.stack([U[lab == g].mean(0) if (lab == g).any() else U.mean(0) for g in range(len(caps))])[None])) ** 2).sum(2) if False else None
        C = np.stack([U[lab == g].mean(0) if (lab == g).any() else U.mean(0) for g in range(len(caps))])
        D = ((U[:, None] - C[None]) ** 2).sum(2)
        new = balance(D, caps, D.argmin(1))
        if np.array_equal(new, lab):
            break
        lab = new
    C = np.stack([U[lab == g].mean(0) if (lab == g).any() else U.mean(0) for g in range(len(caps))])
    return lab, C

def caps_of(n, big):
    small = n // 8
    caps = np.full(7, small); caps[big] = n - 6 * small
    return caps

def medoid_of(rows, Z):
    A = Z[rows]
    d = np.abs(A[:, None] - A[None, :]).sum(2).sum(1)
    return A[d.argmin()]

def repair_feat(Z, lab, caps, iters=4):
    k = len(caps); prev_lab = None; prev_med = None
    for it in range(iters):
        med = np.zeros((k, Z.shape[1]))
        for g in range(k):
            rows = np.where(lab == g)[0]
            med[g] = medoid_of(rows, Z) if len(rows) else (prev_med[g] if prev_med is not None else Z.mean(0))
        D = np.abs(Z[:, None, :] - med[None]).sum(2)
        lab = balance(D, caps, D.argmin(1))
        if it > 0 and np.array_equal(lab, prev_lab):
            break
        prev_lab = lab.copy(); prev_med = med
    return lab, med

for setname in ("autocorr", "rqa"):
    for seed in (1, 2):
        X, y, child = ml.load(setname)
        for fold in (0, 1):
            te = ml.folds(child, seed, 9)[fold]; tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = ml.standardize(X[tr], X[te])
            A = np.clip(Ztr, -3, 3); B = np.clip(Zte, -3, 3)
            lab0, cen0, U, V = vote_expose(A, B, seed)
            base = ml.hits(lab0, ((V[:, None] - cen0[None]) ** 2).sum(2).argmin(1), y[tr], y[te]).mean()
            big = int(np.bincount(lab0, minlength=7).argmax())
            caps = caps_of(len(A), big)
            # E1: capacitated k-means in embedding
            lab1, C1 = cap_kmeans_emb(U, caps, seed)
            e1 = ml.hits(lab1, ((V[:, None] - C1[None]) ** 2).sum(2).argmin(1), y[tr], y[te]).mean()
            # E2: feature-space medoid repair, test via embedding centroids of repaired groups
            lab2, _ = repair_feat(A, lab0, caps)
            C2 = np.stack([U[lab2 == g].mean(0) if (lab2 == g).any() else U.mean(0) for g in range(7)])
            e2 = ml.hits(lab2, ((V[:, None] - C2[None]) ** 2).sum(2).argmin(1), y[tr], y[te]).mean()
            print(f"{setname} s{seed} f{fold}: base {base:.3f} | E1 emb-cap {e1:.3f} | E2 feat-rep+emb {e2:.3f}")

```

```
script: scripts/step03.py
exit code: 0   time: 14.7 s
--- stdout ---
autocorr s1 f0: base 0.938 | E1 emb-cap 0.938 | E2 feat-rep+emb 0.938
autocorr s1 f1: base 0.938 | E1 emb-cap 0.938 | E2 feat-rep+emb 0.938
autocorr s2 f0: base 0.979 | E1 emb-cap 0.979 | E2 feat-rep+emb 0.979
autocorr s2 f1: base 0.812 | E1 emb-cap 0.812 | E2 feat-rep+emb 0.812
rqa s1 f0: base 0.646 | E1 emb-cap 0.583 | E2 feat-rep+emb 0.562
rqa s1 f1: base 0.604 | E1 emb-cap 0.604 | E2 feat-rep+emb 0.625
rqa s2 f0: base 0.708 | E1 emb-cap 0.625 | E2 feat-rep+emb 0.729
rqa s2 f1: base 0.521 | E1 emb-cap 0.521 | E2 feat-rep+emb 0.521

```

## run_python Debug autocorr identity; test V2 (keep vote test) and data-driven doubled-group choice on rqa

```python
import numpy as np
import movement_lab as ml
from movement_lab import vote_links

def medoid_of(rows, Z):
    A = Z[rows]
    d = np.abs(A[:, None] - A[None, :]).sum(2).sum(1)
    return A[d.argmin()]

def balance(D, caps, lab):
    cnt = np.bincount(lab, minlength=len(caps)).astype(int)
    while True:
        over = np.where(cnt > caps)[0]
        if len(over) == 0:
            return lab
        avail = np.where(cnt < caps)[0]
        rows = np.where(np.isin(lab, over))[0]
        C = D[np.ix_(rows, avail)] - D[rows, lab[rows]][:, None]
        i, h = np.unravel_index(int(np.argmin(C)), C.shape)
        old = lab[rows[i]]; lab[rows[i]] = avail[h]
        cnt[old] -= 1; cnt[avail[h]] += 1

def repair_feat(Z, lab, caps, iters=6):
    k = len(caps); prev_lab = None; prev_med = None
    for it in range(iters):
        med = np.zeros((k, Z.shape[1]))
        for g in range(k):
            rows = np.where(lab == g)[0]
            med[g] = medoid_of(rows, Z) if len(rows) else (prev_med[g] if prev_med is not None else Z.mean(0))
        D = np.abs(Z[:, None, :] - med[None]).sum(2)
        lab = balance(D, caps, D.argmin(1))
        if it > 0 and np.array_equal(lab, prev_lab):
            break
        prev_lab = lab.copy(); prev_med = med
    return lab, med, prev_med

def caps_of(n, big):
    small = n // 8
    caps = np.full(7, small); caps[big] = n - 6 * small
    return caps

def purity(lab, y):
    T = np.zeros((8, 8), int); np.add.at(T, (lab, y), 1)
    name = T[:, 1:].argmax(1) + 1
    return (name[lab] == y).mean()

for setname in ("autocorr", "rqa"):
    for seed in (1, 2):
        X, y, child = ml.load(setname)
        for fold in (0, 1):
            te = ml.folds(child, seed, 9)[fold]; tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = ml.standardize(X[tr], X[te])
            A = np.clip(Ztr, -3, 3); B = np.clip(Zte, -3, 3)
            lab0, gte0 = vote_links(A, B, seed, maps=30, size=8, passes=100)
            base = ml.hits(lab0, gte0, y[tr], y[te]).mean()
            big = int(np.bincount(lab0, minlength=7).argmax())
            # V2: repair training, keep vote_links test
            lab2, med2, _ = repair_feat(A, lab0, caps_of(len(A), big))
            v2 = ml.hits(lab2, gte0, y[tr], y[te]).mean()
            # best doubled group by min total medoid distance (no labels)
            best = (np.inf, None, None)
            for b in range(7):
                lb, md, _ = repair_feat(A, lab0, caps_of(len(A), b))
                D = np.abs(A - md[lb]).sum(1).sum()
                if D < best[0]:
                    best = (D, b, lb)
            b, lab3 = best[1], best[2]
            Dte = np.abs(B[:, None, :] - med2[None]).sum(1) if False else None
            # test via medoids of the best-candidate repair
            _, med3, _ = repair_feat(A, lab0, caps_of(len(A), b))
            Dte3 = np.abs(B[:, None, :] - med3[None]).sum(2)
            v3 = ml.hits(lab3, Dte3.argmin(1), y[tr], y[te]).mean()
            changed = not np.array_equal(np.sort(lab2), np.sort(lab0)) or not np.array_equal(lab2, lab0)
            print(f"{setname} s{seed} f{fold}: base {base:.3f} | V2 {v2:.3f} | V3-bestbig(b={b}) {v3:.3f} | rep-changed {changed} purity {purity(lab0,y[tr]):.3f}->{purity(lab2,y[tr]):.3f}")

```

```
script: scripts/step04.py
exit code: 0   time: 19.5 s
--- stdout ---
autocorr s1 f0: base 0.938 | V2 0.938 | V3-bestbig(b=6) 0.833 | rep-changed True purity 0.893->0.891
autocorr s1 f1: base 0.938 | V2 0.938 | V3-bestbig(b=3) 0.792 | rep-changed True purity 0.893->0.911
autocorr s2 f0: base 0.979 | V2 0.979 | V3-bestbig(b=0) 0.854 | rep-changed True purity 0.896->0.896
autocorr s2 f1: base 0.812 | V2 0.812 | V3-bestbig(b=5) 0.667 | rep-changed True purity 0.909->0.935
rqa s1 f0: base 0.646 | V2 0.625 | V3-bestbig(b=4) 0.521 | rep-changed True purity 0.688->0.594
rqa s1 f1: base 0.604 | V2 0.604 | V3-bestbig(b=3) 0.604 | rep-changed True purity 0.641->0.557
rqa s2 f0: base 0.708 | V2 0.667 | V3-bestbig(b=3) 0.542 | rep-changed True purity 0.672->0.596
rqa s2 f1: base 0.521 | V2 0.500 | V3-bestbig(b=0) 0.396 | rep-changed True purity 0.648->0.625

```

## score Capacity-constrained spectral reading: repair vote_links training groups to 6 small + 1 doubled (largest group) via Manhattan medoid moves; test rows to nearest repaired medoid. Test-row capacities omitted because the scorer forbids a test row's group depending on other test rows.

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    n, k = len(Ztr), 7
    big = int(np.bincount(gtr, minlength=k).argmax())
    small = n // 8 if n % 8 == 0 else n // 7
    caps = np.full(k, small)
    caps[big] = n - 6 * small

    def medoids(lab):
        med = np.zeros((k, Ztr.shape[1]))
        for g in range(k):
            rows = np.where(lab == g)[0]
            if len(rows) == 0:
                med[g] = Ztr.mean(0)
            else:
                A = Ztr[rows]
                d = np.abs(A[:, None] - A[None, :]).sum(2).sum(1)
                med[g] = A[d.argmin()]
        return med

    def balance(D, lab):
        cnt = np.bincount(lab, minlength=k).astype(int)
        while True:
            over = np.where(cnt > caps)[0]
            if len(over) == 0:
                return lab
            avail = np.where(cnt < caps)[0]
            rows = np.where(np.isin(lab, over))[0]
            C = D[np.ix_(rows, avail)] - D[rows, lab[rows]][:, None]
            i, h = np.unravel_index(int(np.argmin(C)), C.shape)
            old = lab[rows[i]]
            lab[rows[i]] = avail[h]
            cnt[old] -= 1
            cnt[avail[h]] += 1

    lab = gtr.copy()
    prev_lab = None
    for _ in range(6):
        med = medoids(lab)
        D = np.abs(Ztr[:, None, :] - med[None]).sum(2)
        lab = balance(D, D.argmin(1))
        if prev_lab is not None and np.array_equal(lab, prev_lab):
            break
        prev_lab = lab.copy()
    med = medoids(lab)
    gte = np.abs(Zte[:, None, :] - med[None]).sum(2).argmin(1)
    return lab, gte
```

```
mean 0.8600, best so far 0.8944 on the same seeds: -0.0345 (standard error 0.0048; children better / worse: 7 / 45)
  rqa       0.5567  (-0.0810)
  autocorr  0.8796  (-0.0266)
  spectr    0.9734  (-0.0081)
  mix       0.9479  (-0.0301)
  tsfresh   0.9421  (-0.0266)
time 44.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the capacity-constrained spectral reading: after vote_links (maps=30, size=8, passes=100, clipped features), the training groups are repaired to the known design sizes — six groups of len(Ztr)//8 rows and one doubled group (the initially largest group, taken as crawling) — by iteratively recomputing each group's clipped Manhattan medoid and greedily moving rows between groups until total distance stops improving and capacities are met. Test rows are then placed at the nearest repaired medoid using the same distance matrix. The test-row capacity step from the idea could not be implemented as written: jointly enforcing capacities on test rows makes a test row's group depend on the other test rows, which the scorer forbids ("placed one by one"), so test rows are assigned independently to the nearest medoid.

Scores: the fixed scorer gives mean 0.8600 vs the current best 0.8944 (−0.0345, SE 0.0048; 7 children better / 45 worse), and it is worse on every one of the five feature sets (rqa −0.081, autocorr −0.027, spectr −0.008, mix −0.030, tsfresh −0.027). Local checks on 8 folds agreed: medoid-distance test placement lost to vote_links' spectral-embedding placement on every autocorr fold (e.g. 0.854 vs 0.938), and keeping vote_links' test assignment was neutral-to-worse.

Most likely reason: the hard capacity constraint assumes the largest spectral group is the doubled task (crawling). On weak feature sets (rqa) the embedding clusters do not align with tasks, so the largest group is usually not crawling and forcing exact sizes (96/48×6) scrambles an already-poor grouping — purity dropped and accuracy fell most exactly there. On strong sets the repair barely changes anything while the medoid-distance test placement is cruder than the embedding-based one. (guess) A softer or data-driven choice of the doubled group might recover some loss, but that departs from the idea and the evidence shows the medoid test placement itself is the weaker link, so the idea as stated does not improve the method.
