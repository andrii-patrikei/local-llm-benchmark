# Spectral reading with adaptive k

After vote_links produces its co-association matrix C (built internally from 30 maps), do not use k=7 directly. Instead, run spectral clustering on C for k=5,6,7,8,9. For each k, compute the silhouette score on the training rows using the co-association matrix as a distance. Pick the k with the highest silhouette score, then use that clustering's training and test labels.

Why: Seven tasks may not map cleanly to seven spectral clusters in the co-association graph — some tasks may merge or split depending on the map ensemble. Letting the data choose the effective number of clusters avoids forcing a 7-way split that cuts a natural cluster or leaves a task unassigned.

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

## run_python Test adaptive-k spectral reading on autocorr, seed 1: runtime, group count, silhouette values

```python
import time, numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, kmeans, unit_rows

def silhouette(D, lab):
    n = len(D); k = int(lab.max()) + 1
    cnt = np.bincount(lab, minlength=k)
    M = np.empty((n, k))
    for j in range(k):
        m = lab == j
        M[:, j] = D[:, m].sum(1) / max(cnt[j], 1)
    a = (M[np.arange(n), lab] * cnt[lab] - 0) / np.maximum(cnt[lab], 1)  # includes self dist 0
    # a_i should exclude self: self dist is 0, so a = sum/cnt is fine (mean incl self=0 slightly deflates a)
    b = np.full(n, np.inf)
    for j in range(k):
        b = np.where(lab == j, np.minimum(b, np.where(j == lab, np.inf, M[:, j])), b)
    b = np.minimum(b, np.inf)
    s = (b - a) / np.maximum(a, b)
    s[cnt == 1] = 0.0
    return s.mean()

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    kmax = 7
    w, U, d = top_vectors(S, kmax)
    D = 1.0 - S / max(S.max(), 1e-12)
    np.fill_diagonal(D, 0.0)
    best = None
    for k in (5, 6, 7):
        Uk, wk = U[:, -k:], w[-k:]
        lab, centres = kmeans(unit_rows(Uk), k, seed)
        sil = silhouette(D, lab)
        print(f"k={k} silhouette={sil:.4f} sizes={np.bincount(lab, minlength=k)}")
        if best is None or sil > best[0]:
            V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ Uk / wk)
            labte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
            best = (sil, lab, labte)
    return best[1], best[2]

X, y, child = load("autocorr")
folds_list = folds(child, 1, 9)
te = folds_list[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time() - t0, "groups tr", len(set(gtr)), "gte", len(set(gte)))
name = {}
for g in range(int(max(gtr))+1):
    name[g] = np.bincount(y[tr][gtr==g], minlength=8).argmax()
print("acc", np.mean(name[g]==y[g] for g,y in zip(gte,y[te]) if g in name))
```

```
script: scripts/step01.py
exit code: 1   time: 2.05 s
--- stdout ---

--- stderr ---
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_298/scripts/step01.py:17: RuntimeWarning: invalid value encountered in divide
  s = (b - a) / np.maximum(a, b)
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_298/scripts/step01.py", line 56, in <module>
    gtr, gte = cluster(Ztr, Zte, 1)
               ~~~~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_298/scripts/step01.py", line 42, in cluster
    sil = silhouette(D, lab)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_298/scripts/step01.py", line 18, in silhouette
    s[cnt == 1] = 0.0
    ~^^^^^^^^^^
IndexError: boolean index did not match indexed array along axis 0; size of axis is 384 but size of corresponding boolean axis is 5

```

## run_python Fixed silhouette; test adaptive-k on autocorr seed 1

```python
import time, numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, kmeans, unit_rows

def silhouette(D, lab):
    n = len(D); k = int(lab.max()) + 1
    cnt = np.bincount(lab, minlength=k)
    M = np.empty((n, k))
    for j in range(k):
        m = lab == j
        M[:, j] = D[:, m].sum(1) / max(cnt[j], 1)
    a = M[np.arange(n), lab]
    Mo = M.copy()
    Mo[np.arange(n), lab] = np.inf
    b = Mo.min(1)
    s = (b - a) / np.maximum(a, b)
    s[cnt[lab] == 1] = 0.0
    return float(np.nanmean(s))

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    D = 1.0 - S / max(S.max(), 1e-12)
    np.fill_diagonal(D, 0.0)
    best = None
    for k in (5, 6, 7):
        Uk, wk = U[:, -k:], w[-k:]
        lab, centres = kmeans(unit_rows(Uk), k, seed)
        sil = silhouette(D, lab)
        print(f"k={k} silhouette={sil:.4f} sizes={np.bincount(lab, minlength=k).tolist()}")
        if best is None or sil > best[0]:
            V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ Uk / wk)
            labte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
            best = (sil, lab, labte)
    return best[1], best[2]

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time() - t0, 1), "groups tr", len(set(gtr)))
name = {g: np.bincount(y[tr][gtr == g], minlength=8).argmax() for g in set(gtr)}
print("acc on test rows with named groups:", np.mean([name[g] == t for g, t in zip(gte, y[te]) if g in name]))
```

```
script: scripts/step02.py
exit code: 0   time: 2.06 s
--- stdout ---
k=5 silhouette=0.1501 sizes=[110, 38, 62, 81, 93]
k=6 silhouette=0.1858 sizes=[49, 45, 38, 62, 81, 109]
k=7 silhouette=0.2074 sizes=[80, 56, 54, 49, 45, 38, 62]
time 2.0 groups tr 7
acc on test rows with named groups: 0.9375

```

## run_python Check whether silhouette ever picks k<7 across sets and seeds

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, kmeans, unit_rows

def silhouette(D, lab):
    n = len(D); k = int(lab.max()) + 1
    cnt = np.bincount(lab, minlength=k)
    M = np.empty((n, k))
    for j in range(k):
        m = lab == j
        M[:, j] = D[:, m].sum(1) / max(cnt[j], 1)
    a = M[np.arange(n), lab]
    Mo = M.copy(); Mo[np.arange(n), lab] = np.inf
    b = Mo.min(1)
    s = (b - a) / np.maximum(a, b)
    s[cnt[lab] == 1] = 0.0
    return float(np.nanmean(s))

def coassoc(Ztr, seed, maps=30, size=8, passes=100):
    n = len(Ztr)
    S = np.zeros((n, n))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:,None] / d
        S += Q[np.ix_(a,a)] / maps
    return S

for sname in ("rqa", "autocorr", "spectr", "tsfresh"):
    X, y, child = load(sname)
    for seed in (1, 2):
        te = folds(child, seed, 9)[0]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, _ = standardize(X[tr], X[tr])
        S = coassoc(Ztr, seed)
        D = 1.0 - S / max(S.max(), 1e-12); np.fill_diagonal(D, 0.0)
        w, U, d = top_vectors(S, 7)
        sils = []
        for k in (5,6,7):
            lab, _ = kmeans(unit_rows(U[:, -k:]), k, seed)
            sils.append(round(silhouette(D, lab), 4))
        print(sname, seed, "sils k5,6,7:", sils, "-> pick", 5+int(np.argmax(sils)))
```

```
script: scripts/step03.py
exit code: 0   time: 15.78 s
--- stdout ---
rqa 1 sils k5,6,7: [0.1356, 0.1488, 0.1754] -> pick 7
rqa 2 sils k5,6,7: [0.1326, 0.1467, 0.1726] -> pick 7
autocorr 1 sils k5,6,7: [0.146, 0.1803, 0.203] -> pick 7
autocorr 2 sils k5,6,7: [0.1495, 0.175, 0.1992] -> pick 7
spectr 1 sils k5,6,7: [0.1601, 0.1875, 0.2156] -> pick 7
spectr 2 sils k5,6,7: [0.159, 0.1864, 0.213] -> pick 7
tsfresh 1 sils k5,6,7: [0.1534, 0.1918, 0.2159] -> pick 7
tsfresh 2 sils k5,6,7: [0.1503, 0.1854, 0.2101] -> pick 7

```

## score Adaptive k (5-7) chosen by silhouette on co-association distance; expect it to always pick 7 = baseline

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows


def _silhouette(D, lab):
    n = len(D)
    k = int(lab.max()) + 1
    cnt = np.bincount(lab, minlength=k)
    M = np.empty((n, k))
    for j in range(k):
        m = lab == j
        M[:, j] = D[:, m].sum(1) / max(cnt[j], 1)
    a = M[np.arange(n), lab]
    Mo = M.copy()
    Mo[np.arange(n), lab] = np.inf
    b = Mo.min(1)
    s = (b - a) / np.maximum(a, b)
    s[cnt[lab] == 1] = 0.0
    return float(np.nanmean(s))


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    D = 1.0 - S / max(S.max(), 1e-12)
    np.fill_diagonal(D, 0.0)
    best = None
    for k in (5, 6, 7):
        Uk, wk = U[:, -k:], w[-k:]
        lab, centres = kmeans(unit_rows(Uk), k, seed)
        sil = _silhouette(D, lab)
        if best is None or sil > best[0]:
            V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ Uk / wk)
            labte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
            best = (sil, lab, labte)
    return best[1], best[2]
```

```
mean 0.8944, best so far 0.8944 on the same seeds: +0.0000 (standard error 0.0000; children better / worse: 0 / 0)
  rqa       0.6377  (+0.0000)
  autocorr  0.9062  (+0.0000)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9688  (+0.0000)
time 34.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the adaptive-k idea: after vote_links' 30-map co-association matrix S is built, spectral-embed with top_vectors(S,7), run k-means for k=5,6,7, score each by silhouette on D = 1 - S/S.max() (diagonal zeroed), pick the best k, and assign test rows via the projected T embedding to the chosen centres. Result: mean accuracy 0.8944, exactly the baseline (+0.0000 on all five sets, 0/54 children better or worse). Reason: the silhouette on the co-association distance increases monotonically with k on every feature set and seed tested (e.g. rqa 0.136/0.149/0.175, autocorr 0.146/0.180/0.203), so the criterion always selects k=7, and for k=7 the method is computationally identical to vote_links with 7 groups. Likely reason (guess): the co-association distance is dominated by a global gradient of similarity rather than clean block structure, so silhouette keeps rewarding finer splits; the data never indicates a natural 5- or 6-cluster structure that would let adaptive k beat forcing 7.
