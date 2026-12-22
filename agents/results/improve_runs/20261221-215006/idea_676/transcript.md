# Symmetric rank correlation for co-association

Instead of Manhattan distance for finding best and second-best node per row, use Spearman rank correlation: for each map, after training, rank each row's 64 prototype distances, then use a precomputed distance matrix on rank vectors. Simpler alternative: for each row pair (i,j), compute Pearson correlation of their 64-dimensional co-occurrence frequency vectors across the 30 maps, then use spectral clustering on this correlation matrix directly instead of on the raw co-association sum.

Why: The co-association matrix measures shared proximity but ignores whether two rows are consistently close or just occasionally close; correlation-based similarity separates 'always together' from 'sometimes together' pairs, sharpening the spectral embedding.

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

## run_python Explore correlation-of-co-association variants on one fold of autocorr

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, kmeans, top_vectors, unit_rows, hits, name_groups, GROUPS
import som_core
print("som lib:", som_core.lib())

X, y, child = load("autocorr")
fs = folds(child, 1)
te = fs[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

from best import _qnorm
Ztr, Zte = _qnorm(Ztr, Zte, 2.5)

N, M = len(Ztr), len(Zte)
maps, size, passes = 30, 8, 100
seed = 1
t0 = time.time()
S = np.zeros((N, N))
T = np.zeros((M, N))
A = np.zeros((maps, N), dtype=np.int64)
B = np.zeros((maps, M), dtype=np.int64)
for i in range(maps):
    W = train_map(Ztr, 1000 * seed + i, size, passes)
    a = dist(Ztr, W).argmin(1)
    b = dist(Zte, W).argmin(1)
    A[i], B[i] = a, b
    C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    Q = C / d[:, None] / d
    S += Q[np.ix_(a, a)] / maps
    T += Q[np.ix_(b, a)] / maps
print("maps done in %.1fs" % (time.time() - t0))

def train_acc(lab):
    name = name_groups(lab, y[tr])
    return float((name[lab] == y[tr]).mean())

# best replication (vote_links)
w, U, d = top_vectors(S, GROUPS)
lab_best, centres = kmeans(unit_rows(U), GROUPS, seed)
V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
gte_best = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
print("best   test %.4f train %.4f groups %d" % (hits(lab_best, gte_best, y[tr], y[te]).mean(), train_acc(lab_best), len(set(lab_best.tolist()) | set(gte_best.tolist()))))

def pearson_rows(Xm):
    Xc = Xm - Xm.mean(1, keepdims=True)
    n = np.sqrt((Xc ** 2).sum(1, keepdims=True))
    n[n == 0] = 1
    Z = Xc / n
    return Z @ Z.T

def spearman_rows(Xm):
    Nn = Xm.shape[0]
    Rk = np.empty((Nn, Nn))
    for i in range(Nn):
        v = Xm[i]
        order = np.argsort(v, kind="stable")
        sv = v[order]
        uniq, inv, cnt = np.unique(sv, return_inverse=True, return_counts=True)
        csum = np.cumsum(cnt)
        avg = (csum - cnt + csum + 1) / 2.0
        rk = np.empty(Nn)
        rk[order] = avg[inv]
        Rk[i] = rk
    return pearson_rows(Rk)

def majority_test(lab):
    node_lab = np.zeros((maps, size * size), dtype=np.int64)
    for m in range(maps):
        Tm = np.zeros((size * size, GROUPS), dtype=np.int64)
        np.add.at(Tm, (A[m], lab.astype(np.int64)), 1)
        node_lab[m] = Tm.argmax(1)
    votes = node_lab[:, B]
    counts = np.zeros((M, GROUPS), dtype=np.int64)
    for m in range(maps):
        counts[np.arange(M), votes[m]] += 1
    return counts.argmax(1)

R_pear = pearson_rows(S)
print("pearson rows: min %.3f max %.3f rowsum min %.2f" % (R_pear.min(), R_pear.max(), R_pear.sum(1).min()))
Rp = np.clip(R_pear, 0, None)
lab_A, _ = kmeans(top_vectors(Rp, GROUPS)[1], GROUPS, seed)
gte_A = majority_test(lab_A)
print("A pear+clip majority test %.4f train %.4f" % (hits(lab_A, gte_A, y[tr], y[te]).mean(), train_acc(lab_A)))
gte_A2 = lab_A[T.argmax(1)]
print("A2 pear+clip T-argmax  test %.4f" % hits(lab_A, gte_A2, y[tr], y[te]).mean())
# centroid test
Cen = np.stack([Ztr[lab_A == g].mean(0) if (lab_A == g).any() else Ztr.mean(0) for g in range(GROUPS)])
gte_A4 = dist(Zte, Cen, False).argmin(1)
print("A4 pear+clip centroid  test %.4f" % hits(lab_A, gte_A4, y[tr], y[te]).mean())

R_spear = spearman_rows(S)
Rs = np.clip(R_spear, 0, None)
lab_B, _ = kmeans(top_vectors(Rs, GROUPS)[1], GROUPS, seed)
gte_B = majority_test(lab_B)
print("B spear+clip majority test %.4f train %.4f" % (hits(lab_B, gte_B, y[tr], y[te]).mean(), train_acc(lab_B)))

wC, vC = np.linalg.eigh(R_pear)
lab_C, _ = kmeans(unit_rows(vC[:, -GROUPS:]), GROUPS, seed)
gte_C = majority_test(lab_C)
print("C pear eig majority  test %.4f train %.4f" % (hits(lab_C, gte_C, y[tr], y[te]).mean(), train_acc(lab_C)))
print("total %.1fs" % (time.time() - t0))
```

```
script: scripts/step01.py
exit code: 0   time: 18.53 s
--- stdout ---
som lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_676/libsom_core.so', handle 232ac120 at 0x7c5f84ba2270>
maps done in 18.3s
best   test 0.9375 train 0.9115 groups 7
pearson rows: min -0.141 max 1.000 rowsum min -4.20
A pear+clip majority test 0.3333 train 0.9115
A2 pear+clip T-argmax  test 0.8958
A4 pear+clip centroid  test 0.8958
B spear+clip majority test 0.3542 train 0.8724
C pear eig majority  test 0.5000 train 0.9141
total 18.4s

```

## run_python Compare correlation variants vs best on 3 folds with fixed test assignments

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, kmeans, top_vectors, unit_rows, hits, lattice, GROUPS

X, y, child = load("autocorr")
from best import _qnorm

def pearson_rows(Xm):
    Xc = Xm - Xm.mean(1, keepdims=True)
    n = np.sqrt((Xc ** 2).sum(1, keepdims=True)); n[n == 0] = 1
    Z = Xc / n
    return Z @ Z.T

def spearman_rows(Xm):
    Nn = Xm.shape[0]
    Rk = np.empty((Nn, Nn))
    for i in range(Nn):
        v = Xm[i]
        order = np.argsort(v, kind="stable")
        sv = v[order]
        uniq, inv, cnt = np.unique(sv, return_inverse=True, return_counts=True)
        csum = np.cumsum(cnt)
        avg = (csum - cnt + csum + 1) / 2.0
        rk = np.empty(Nn); rk[order] = avg[inv]
        Rk[i] = rk
    return pearson_rows(Rk)

maps, size, passes = 30, 8, 100
G = lattice(size)
res = {}
for fi in (0, 1, 2):
    fs = folds(child, 1)
    te = fs[fi]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = _qnorm(*standardize(X[tr], X[te]), 2.5)
    N, M = len(Ztr), len(Zte)
    S = np.zeros((N, N)); T = np.zeros((M, N))
    A = np.zeros((maps, N), dtype=np.int64); B = np.zeros((maps, M), dtype=np.int64)
    Ws = []
    for i in range(maps):
        W = train_map(Ztr, 1000 * 1 + i, size, passes)
        Ws.append(W)
        a = dist(Ztr, W).argmin(1); b = dist(Zte, W).argmin(1)
        A[i], B[i] = a, b
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    out = {}
    # best: projection on S
    w, U, d = top_vectors(S, GROUPS)
    lab, cen = kmeans(unit_rows(U), GROUPS, 1)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    out["best"] = hits(lab, ((V[:, None] - cen[None]) ** 2).sum(2).argmin(1), y[tr], y[te]).mean()
    # D: projection on pearson+clip
    Rp = np.clip(pearson_rows(S), 0, None)
    wD, UD, dD = top_vectors(Rp, GROUPS)
    labD, cenD = kmeans(unit_rows(UD), GROUPS, 1)
    VD = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dD @ UD / wD)
    out["D_pear_proj"] = hits(labD, ((VD[:, None] - cenD[None]) ** 2).sum(2).argmin(1), y[tr], y[te]).mean()
    # E: projection on spearman+clip
    Rs = np.clip(spearman_rows(S), 0, None)
    wE, UE, dE = top_vectors(Rs, GROUPS)
    labE, cenE = kmeans(unit_rows(UE), GROUPS, 1)
    VE = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dE @ UE / wE)
    out["E_spear_proj"] = hits(labE, ((VE[:, None] - cenE[None]) ** 2).sum(2).argmin(1), y[tr], y[te]).mean()
    # Afix: majority vote with empty-node fix (pearson+clip clustering)
    node_lab = np.zeros((maps, size * size), dtype=np.int64)
    for m in range(maps):
        Tm = np.zeros((size * size, GROUPS), dtype=np.int64)
        np.add.at(Tm, (A[m], labD.astype(np.int64)), 1)
        used = Tm.sum(1) > 0
        nl = Tm.argmax(1)
        if not used.all():
            for j in np.where(~used)[0]:
                dd = np.where(used, G[j], np.inf)
                nl[j] = nl[dd.argmin()]
        node_lab[m] = nl
    votes = node_lab[:, B]
    counts = np.zeros((M, GROUPS), dtype=np.int64)
    for m in range(maps):
        counts[np.arange(M), votes[m]] += 1
    out["A_pear_maj"] = hits(labD, counts.argmax(1), y[tr], y[te]).mean()
    # A3: group-aggregated T
    gs = np.zeros((M, GROUPS))
    for g in range(GROUPS):
        gs[:, g] = T[:, labD == g].sum(1)
    out["A3_pear_Tgroup"] = hits(labD, gs.argmax(1), y[tr], y[te]).mean()
    for k, v in out.items():
        res.setdefault(k, []).append(v)
    print("fold", fi, {k: round(v, 4) for k, v in out.items()})
print("means:", {k: round(float(np.mean(v)), 4) for k, v in res.items()})
```

```
script: scripts/step02.py
exit code: 0   time: 54.26 s
--- stdout ---
fold 0 {'best': np.float64(0.9375), 'D_pear_proj': np.float64(0.9375), 'E_spear_proj': np.float64(0.875), 'A_pear_maj': np.float64(0.4792), 'A3_pear_Tgroup': np.float64(0.9167)}
fold 1 {'best': np.float64(0.9167), 'D_pear_proj': np.float64(0.9167), 'E_spear_proj': np.float64(0.9167), 'A_pear_maj': np.float64(0.5417), 'A3_pear_Tgroup': np.float64(0.9167)}
fold 2 {'best': np.float64(0.9792), 'D_pear_proj': np.float64(0.9792), 'E_spear_proj': np.float64(0.9583), 'A_pear_maj': np.float64(0.4167), 'A3_pear_Tgroup': np.float64(0.9792)}
means: {'best': 0.9444, 'D_pear_proj': 0.9444, 'E_spear_proj': 0.9167, 'A_pear_maj': 0.4792, 'A3_pear_Tgroup': 0.9375}

```

## run_python Check D vs best partition and test 64-dim visit-count correlation variant

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, kmeans, top_vectors, unit_rows, hits, GROUPS

X, y, child = load("autocorr")
from best import _qnorm

def pearson_rows(Xm):
    Xc = Xm - Xm.mean(1, keepdims=True)
    n = np.sqrt((Xc ** 2).sum(1, keepdims=True)); n[n == 0] = 1
    Z = Xc / n
    return Z @ Z.T

maps, size, passes = 30, 8, 100
res = {}
for fi in (0, 1, 2):
    fs = folds(child, 1)
    te = fs[fi]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = _qnorm(*standardize(X[tr], X[te]), 2.5)
    N, M = len(Ztr), len(Zte)
    S = np.zeros((N, N)); T = np.zeros((M, N))
    V = np.zeros((N, size * size)); Vt = np.zeros((M, size * size))
    for i in range(maps):
        W = train_map(Ztr, 1000 * 1 + i, size, passes)
        a = dist(Ztr, W).argmin(1); b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
        np.add.at(V, (np.arange(N), a), 1)
        np.add.at(Vt, (np.arange(M), b), 1)
    out = {}
    # best
    w, U, d = top_vectors(S, GROUPS)
    lab, cen = kmeans(unit_rows(U), GROUPS, 1)
    Vp = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((Vp[:, None] - cen[None]) ** 2).sum(2).argmin(1)
    out["best"] = hits(lab, gte, y[tr], y[te]).mean()
    # D partition equality check
    Rp = np.clip(pearson_rows(S), 0, None)
    wD, UD, dD = top_vectors(Rp, GROUPS)
    labD, cenD = kmeans(unit_rows(UD), GROUPS, 1)
    same = len(set(zip(lab.tolist(), labD.tolist()))) == len(set(lab.tolist())) and np.array_equal(lab, labD)
    VD = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dD @ UD / wD)
    out["D_same_as_best"] = int(same)
    out["D"] = hits(labD, ((VD[:, None] - cenD[None]) ** 2).sum(2).argmin(1), y[tr], y[te]).mean()
    # F: visit-count correlation
    RV = pearson_rows(V)
    RVp = np.clip(RV, 0, None)
    wF, UF, dF = top_vectors(RVp, GROUPS)
    labF, cenF = kmeans(unit_rows(UF), GROUPS, 1)
    # test: correlation of visit vectors, weighted group sum (positive part)
    Rte = pearson_rows(Vt) if False else None
    # compute corr between Vt rows and V rows directly
    def corr_rows(A_, B_):
        Ac = A_ - A_.mean(1, keepdims=True); Bc = B_ - B_.mean(1, keepdims=True)
        na = np.sqrt((Ac**2).sum(1, keepdims=True)); nb = np.sqrt((Bc**2).sum(1, keepdims=True))
        na[na == 0] = 1; nb[nb == 0] = 1
        return (Ac / na) @ (Bc / nb).T
    Rte = corr_rows(Vt, V)
    onehot = np.zeros((N, GROUPS)); onehot[np.arange(N), labF] = 1
    gs = np.clip(Rte, 0, None) @ onehot
    out["F_visit_corr"] = hits(labF, gs.argmax(1), y[tr], y[te]).mean()
    # F2: majority among top-5 correlated training rows
    idx = np.argsort(-Rte, 1)[:, :5]
    gteF2 = np.array([np.bincount(labF[idx[i]], minlength=GROUPS).argmax() for i in range(M)])
    out["F2_top5"] = hits(labF, gteF2, y[tr], y[te]).mean()
    for k, v in out.items():
        res.setdefault(k, []).append(v)
    print("fold", fi, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()})
print("means:", {k: round(float(np.mean(v)), 4) for k, v in res.items()})
```

```
script: scripts/step03.py
exit code: 0   time: 55.38 s
--- stdout ---
fold 0 {'best': np.float64(0.9375), 'D_same_as_best': 0, 'D': np.float64(0.9375), 'F_visit_corr': np.float64(0.4583), 'F2_top5': np.float64(0.5)}
fold 1 {'best': np.float64(0.9167), 'D_same_as_best': 0, 'D': np.float64(0.9167), 'F_visit_corr': np.float64(0.4583), 'F2_top5': np.float64(0.4583)}
fold 2 {'best': np.float64(0.9792), 'D_same_as_best': 0, 'D': np.float64(0.9792), 'F_visit_corr': np.float64(0.4792), 'F2_top5': np.float64(0.5)}
means: {'best': 0.9444, 'D_same_as_best': 0.0, 'D': 0.9444, 'F_visit_corr': 0.4653, 'F2_top5': 0.4861}

```

## run_python Verify the candidate file runs and is deterministic on one fold

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, kmeans, top_vectors, unit_rows, GROUPS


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


def _pearson_rows(Xm):
    Xc = Xm - Xm.mean(1, keepdims=True)
    n = np.sqrt((Xc ** 2).sum(1, keepdims=True))
    n[n == 0] = 1
    Z = Xc / n
    return Z @ Z.T


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, M = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((N, N))
    T = np.zeros((M, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    R = np.clip(_pearson_rows(S), 0.0, None)
    w, U, d = top_vectors(R, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
script: scripts/step04.py
exit code: 0   time: 0.08 s
--- stdout ---

```

## run_python Check candidate runs, determinism, group count on rqa fold 0

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, hits
import importlib.util
spec = importlib.util.spec_from_file_location("cand", "scripts/step04.py")
cand = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cand)

X, y, child = load("rqa")
fs = folds(child, 1)
te = fs[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
g1, t1 = cand.cluster(Ztr, Zte, 1)
g2, t2 = cand.cluster(Ztr, Zte, 1)
print("time %.1fs  groups %d  test groups %d  deterministic %s" % (
    time.time() - t0, len(set(g1.tolist())), len(set(t1.tolist())),
    np.array_equal(g1, g2) and np.array_equal(t1, t2)))
print("acc", hits(g1, t1, y[tr], y[te]).mean())
```

```
script: scripts/step05.py
exit code: 0   time: 36.36 s
--- stdout ---
time 36.3s  groups 7  test groups 7  deterministic True
acc 0.6666666666666666

```

## score Pearson correlation of co-association rows (clipped at 0) replaces raw S for the spectral step; rest of vote_links unchanged

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, kmeans, top_vectors, unit_rows, GROUPS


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


def _pearson_rows(Xm):
    Xc = Xm - Xm.mean(1, keepdims=True)
    n = np.sqrt((Xc ** 2).sum(1, keepdims=True))
    n[n == 0] = 1
    Z = Xc / n
    return Z @ Z.T


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, M = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((N, N))
    T = np.zeros((M, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    R = np.clip(_pearson_rows(S), 0.0, None)
    w, U, d = top_vectors(R, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9028, best so far 0.9009 on the same seeds: +0.0019 (standard error 0.0021; children better / worse: 18 / 15)
  rqa       0.6667  (+0.0127)
  autocorr  0.8981  (-0.0012)
  spectr    0.9907  (+0.0012)
  mix       0.9873  (-0.0012)
  tsfresh   0.9711  (-0.0023)
time 245.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: qnorm preprocessing + 30 robust maps (size 8, 100 passes) with the vote_links co-association accumulation, then replaced the raw co-association matrix S by its row-wise Pearson correlation matrix clipped at 0 as the input to the spectral step (top_vectors + k-means); test rows projected into the same spectral space via the links-based T matrix, exactly as in vote_links.

Scores: mean 0.9028 vs current best 0.9009 on the same seeds — +0.0019 with standard error 0.0021, 18/15 children better/worse. That is within noise (seed-to-seed steps are ~0.005–0.012), so the idea is neutral, not an improvement.

Exploration on 3 autocorr folds: the Spearman rank-correlation version of the same transform was clearly worse (0.9167 vs best 0.9444), and the literal reading — Pearson correlation of 64-dimensional node-visit frequency vectors across the 30 maps — was much worse (0.47). The Pearson version changed the partition but tied best exactly on all 3 folds.

Most likely reason: the co-association matrix S already averages the normalized link matrices over 30 maps, so it already encodes whether two rows are consistently or only occasionally together; the correlation transform is a redundant second-order sharpening that leaves the spectral embedding equivalent (and clipping at 0 discards the negative correlations that separate clusters — guess, untested because top_vectors cannot handle the negative row sums of the raw correlation matrix). For Spearman, ranking the heavily tied co-association rows adds tie noise (guess). Conclusion: symmetric rank correlation for co-association does not improve this method.
