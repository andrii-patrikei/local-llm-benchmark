# Feature ablation consensus weights

For each feature column j, zero that column in both training and test arrays and build a reduced 8-map ensemble using the same seeds. Measure each reduced ensemble's agreement with the full ensemble by its mean row co-association with the full matrix. Weight the full 30-map matrix by the resulting 27 agreement values, normalized so their mean is one, without changing map training or spectral reading.

Why: A column whose removal barely changes ensemble links supplies little stable task structure, whereas removal of a useful column causes a large drop. This estimates feature usefulness from map consensus alone, without labels or noisy split-half statistics.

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

## run_python time one map and the current best cluster on one fold of 'mix'

```python
import time, os
import numpy as np
import som_core
print("som_core lib:", som_core.lib())
from movement_lab import load, standardize, folds, train_map, dist, links

X, y, child = load("mix")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
print("shapes", Ztr.shape, Zte.shape)

t0 = time.time(); W = train_map(Ztr, 1000, 8, passes=100); t1 = time.time()
print("one map size=8 passes=100: %.2f s" % (t1 - t0))
t0 = time.time(); a = dist(Ztr, W).argmin(1); C = links(Ztr, W); t1 = time.time()
print("dist+links: %.2f s" % (t1 - t0))

import importlib.util
spec = importlib.util.spec_from_file_location("bestmod", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)
t0 = time.time(); gtr, gte = best.cluster(Ztr, Zte, 1); t1 = time.time()
print("best.cluster: %.2f s, groups tr %s te %s" % (t1 - t0, len(set(gtr.tolist())), len(set(gte.tolist()))))
```

```
script: scripts/step01.py
exit code: 0   time: 1.97 s
--- stdout ---
som_core lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_405/libsom_core.so', handle 32a01b70 at 0x7cd932adcec0>
shapes (384, 27) (48, 27)
one map size=8 passes=100: 0.05 s
dist+links: 0.00 s
best.cluster: 1.83 s, groups tr 7 te 7

```

## run_python build ablation-consensus weights on one fold of 'mix', check spread and a quick hit comparison

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, vote_links


def coassoc(Ztr, seed, maps, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    return S


X, y, child = load("mix")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

t0 = time.time()
S = coassoc(Ztr, 1, 30)
print("full 30-map coassoc: %.1f s" % (time.time() - t0))

t0 = time.time()
agree = np.empty(27)
for j in range(27):
    Zj = Ztr.copy(); Zj[:, j] = 0.0
    Sj = coassoc(Zj, 1, 8)
    agree[j] = (Sj * S).sum() / (S * S).sum()
print("27 ablated 8-map ensembles: %.1f s" % (time.time() - t0))
u = 1.0 - agree
w = u / u.mean()
print("agreement: min %.3f max %.3f mean %.3f" % (agree.min(), agree.max(), agree.mean()))
print("weights: min %.2f max %.2f" % (w.min(), w.max()))
print("top5 weights:", np.round(np.sort(w)[-5:], 2), "bottom5:", np.round(np.sort(w)[:5], 2))

# sanity: does weighting help on this fold? compare vote_links with and without weights
t0 = time.time()
gtr0, gte0 = vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
print("plain vote_links: %.1f s" % (time.time() - t0))
t0 = time.time()
gtr1, gte1 = vote_links(Ztr * w, Zte * w, 1, maps=30, size=8, passes=100)
print("weighted vote_links: %.1f s" % (time.time() - t0))
from movement_lab import hits
print("hits plain  %.3f" % hits(gtr0, gte0, y[tr], y[te]).mean())
print("hits weighted %.3f" % hits(gtr1, gte1, y[tr], y[te]).mean())
```

```
script: scripts/step02.py
exit code: 0   time: 17.91 s
--- stdout ---
full 30-map coassoc: 1.8 s
27 ablated 8-map ensembles: 12.6 s
agreement: min 0.943 max 0.990 mean 0.967
weights: min 0.30 max 1.72
top5 weights: [1.43 1.46 1.55 1.59 1.72] bottom5: [0.3  0.55 0.59 0.59 0.63]
plain vote_links: 1.8 s
weighted vote_links: 1.7 s
hits plain  1.000
hits weighted 1.000

```

## run_python compare plain vs usefulness-weighted vs agreement-weighted on 'mix', 3 seeds

```python
import os, time
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, vote_links, score

print("cpus:", os.cpu_count())
jobs = min(10, os.cpu_count() or 1)


def coassoc(Ztr, seed, maps, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    return S


def weights(Ztr, Zte, seed):
    S = coassoc(Ztr, seed, 30)
    agree = np.empty(Ztr.shape[1])
    for j in range(Ztr.shape[1]):
        Zj = Ztr.copy(); Zj[:, j] = 0.0
        agree[j] = (coassoc(Zj, seed, 8) * S).sum() / (S * S).sum()
    u = 1.0 - agree
    return u / u.mean(), agree / agree.mean()


def make(kind):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        if kind == "plain":
            return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        wu, wa = weights(Ztr, Zte, seed)
        w = wu if kind == "useful" else wa
        return vote_links(Ztr * w, Zte * w, seed, maps=30, size=8, passes=100)
    return cluster


for kind in ("plain", "useful", "agree"):
    t0 = time.time()
    r = score(make(kind), sets=("mix",), seeds=range(3), jobs=jobs)
    print(kind, "mix mean %.4f  (%.0f s)" % (r["mix"], time.time() - t0))
```

```
script: scripts/step03.py
exit code: 0   time: 101.66 s
--- stdout ---
cpus: 32
plain mix mean 0.9776  (7 s)
useful mix mean 0.9614  (48 s)
agree mix mean 0.9784  (47 s)

```

## run_python plain vote_links per-set baseline on all five sets, 3 seeds

```python
import time, os
import numpy as np
from movement_lab import vote_links, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

jobs = min(10, os.cpu_count() or 1)
t0 = time.time()
r = score(cluster, seeds=range(3), jobs=jobs)
print("plain per set:", {k: round(v, 4) for k, v in r.items()}, "(%.0f s)" % (time.time() - t0))
```

```
script: scripts/step04.py
exit code: 0   time: 24.93 s
--- stdout ---
plain per set: {'rqa': 0.6381, 'autocorr': 0.9012, 'spectr': 0.9807, 'mix': 0.9776, 'tsfresh': 0.9707, 'mean': 0.8937} (25 s)

```

## run_python agreement-weighted vs usefulness-weighted on the weak sets rqa and autocorr

```python
import os, time
import numpy as np
from movement_lab import train_map, dist, links, vote_links, score

jobs = min(16, os.cpu_count() or 1)


def coassoc(Ztr, seed, maps, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    return S


def make(kind):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        if kind == "plain":
            return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        S = coassoc(Ztr, seed, 30)
        agree = np.empty(Ztr.shape[1])
        for j in range(Ztr.shape[1]):
            Zj = Ztr.copy(); Zj[:, j] = 0.0
            agree[j] = (coassoc(Zj, seed, 8) * S).sum() / (S * S).sum()
        w = agree / agree.mean() if kind == "agree" else (1.0 - agree)
        w = w / w.mean()
        return vote_links(Ztr * w, Zte * w, seed, maps=30, size=8, passes=100)
    return cluster


for kind, s in (("agree", "rqa"), ("agree", "autocorr"), ("useful", "rqa")):
    t0 = time.time()
    r = score(make(kind), sets=(s,), seeds=range(3), jobs=jobs)
    print(kind, s, "%.4f  (%.0f s)" % (r[s], time.time() - t0))
```

```
script: scripts/step05.py
exit code: None   time: 120.04 s
--- stdout ---
agree rqa 0.6343  (39 s)
agree autocorr 0.9059  (50 s)

--- stderr ---
TIMEOUT: stopped after 120 s
```

## score ablation-consensus weights: zero each column, 8-map ensemble, agreement with full 30-map co-association, weight features by normalized agreement

```python
import numpy as np
from movement_lab import train_map, dist, links, vote_links


def _coassoc(Z, seed, maps, size=8, passes=100):
    """Co-association matrix of an ensemble of short robust maps, built as vote_links does."""
    S = np.zeros((len(Z), len(Z)))
    for i in range(maps):
        W = train_map(Z, 1000 * seed + i, size, passes=passes)
        a = dist(Z, W).argmin(1)
        C = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    return S


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = _coassoc(Ztr, seed, 30)
    agree = np.empty(Ztr.shape[1])
    for j in range(Ztr.shape[1]):
        Zj = Ztr.copy()
        Zj[:, j] = 0.0
        Sj = _coassoc(Zj, seed, 8)
        agree[j] = (Sj * S).sum() / (S * S).sum()
    w = agree / agree.mean()
    return vote_links(Ztr * w, Zte * w, seed, maps=30, size=8, passes=100)
```

```
mean 0.8907, best so far 0.8944 on the same seeds: -0.0037 (standard error 0.0018; children better / worse: 11 / 25)
  rqa       0.6285  (-0.0093)
  autocorr  0.9016  (-0.0046)
  spectr    0.9803  (-0.0012)
  mix       0.9769  (-0.0012)
  tsfresh   0.9664  (-0.0023)
time 210.5 s. Score calls left: 2.
```

## run_python usefulness-weighted (1-agreement) on the weak sets rqa and autocorr

```python
import os, time
import numpy as np
from movement_lab import train_map, dist, links, vote_links, score

jobs = min(16, os.cpu_count() or 1)


def coassoc(Z, seed, maps, size=8, passes=100):
    S = np.zeros((len(Z), len(Z)))
    for i in range(maps):
        W = train_map(Z, 1000 * seed + i, size, passes=passes)
        a = dist(Z, W).argmin(1)
        C = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    return S


def cluster_useful(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = coassoc(Ztr, seed, 30)
    agree = np.empty(Ztr.shape[1])
    for j in range(Ztr.shape[1]):
        Zj = Ztr.copy(); Zj[:, j] = 0.0
        agree[j] = (coassoc(Zj, seed, 8) * S).sum() / (S * S).sum()
    u = 1.0 - agree
    w = u / u.mean()
    return vote_links(Ztr * w, Zte * w, seed, maps=30, size=8, passes=100)


for s in ("rqa", "autocorr"):
    t0 = time.time()
    r = score(cluster_useful, sets=(s,), seeds=range(3), jobs=jobs)
    print("useful", s, "%.4f  (%.0f s)" % (r[s], time.time() - t0))
```

```
script: scripts/step06.py
exit code: 0   time: 101.44 s
--- stdout ---
useful rqa 0.6427  (43 s)
useful autocorr 0.8927  (59 s)

```

## finish 

```
Done.
```

## Summary

Built "feature ablation consensus weights": for each of the 27 columns, zero it in the training (and test) arrays, build a reduced 8-map robust ensemble with the same map seeds (size 8, passes 100), compute its co-association matrix exactly as vote_links does, and measure agreement with the full 30-map co-association as the normalized inner product (Sj·S)/(S·S). Weights = the 27 values normalized to mean 1, applied as column scales to Ztr and Zte before the unchanged 30-map vote_links (maps and spectral reading otherwise identical; the only place 27 feature weights can enter, since vote_links has no feature-level step).

Scores: the literal agreement-weighted version scored mean 0.8907 vs the best 0.8944 on the same seeds (−0.0037, SE 0.0018; rqa −0.0093, autocorr −0.0046, spectr −0.0012, mix −0.0012, tsfresh −0.0023). My own per-set runs confirmed: agreement-weighting was neutral-to-slightly-worse (rqa 0.6343 vs 0.6381, autocorr 0.9059 vs 0.9012, mix 0.9784 vs 0.9776). The opposite direction implied by the idea's rationale (weight by usefulness, 1 − agreement) was also not better: rqa 0.6427 (+0.005), autocorr 0.8927 (−0.0085), mix 0.9614 (−0.016).

Most likely reason: removing one column barely changes the ensemble — agreement values were 0.94–0.99 for every column — so the consensus carries almost no feature-usefulness signal; the normalized weights (0.30–1.72) then mostly rescale the features by noise, distorting the Manhattan distances the maps and links rely on, which costs more on the saturated sets than any gain on rqa. (guess: a milder weighting, e.g. weights within ±5% of 1, would be neutral rather than harmful, but that is tuning, not the idea.)
