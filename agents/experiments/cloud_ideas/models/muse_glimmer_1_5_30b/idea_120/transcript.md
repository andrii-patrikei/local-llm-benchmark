# Weight maps by retraining consistency

For each map i, train W200 with passes=200 as now and also W400 with the same seed and passes=400. Compute winner assignments a200 and a400 for Ztr and set consistency c_i as the fraction of rows with a200 == a400. Replace the uniform 1/maps weight in the S and T accumulations by normalized weights w_i = c_i^2 / sum(c^2), keeping all other vote_links steps unchanged.

Why: Maps whose assignments survive a longer retelling are stable witnesses for weak rqa distinctions; down-weighting wandering maps should reduce spurious crawling splits and preserve the cone shuffle versus bench jumping separation.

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

... [10432 characters cut] ...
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
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

## run_python Test weighted vote_links on rqa seed 1

```python
import time, numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    Ws, a_tr, b_tr, cs = [], [], [], []
    for i in range(maps):
        s = 1000*seed + i
        W200 = train_map(Ztr, s, size, passes=passes)
        W400 = train_map(Ztr, s, size, passes=400)
        a200 = dist(Ztr, W200).argmin(1)
        a400 = dist(Ztr, W400).argmin(1)
        cs.append(float(np.mean(a200 == a400)))
        Ws.append(W200); a_tr.append(a200); b_tr.append(dist(Zte, W200).argmin(1))
    w = np.array(cs)**2; w = w / w.sum()
    print('consistencies:', np.round(cs,3), 'weights:', np.round(w,4))
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W, a, b = Ws[i], a_tr[i], b_tr[i]
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += w[i] * Q[np.ix_(a, a)]
        T += w[i] * Q[np.ix_(b, a)]
    wv, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / wv)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0=time.time()
print(score(cluster, sets=("rqa",), seeds=(1,)))
print('elapsed', time.time()-t0)

```

```
script: scripts/step01.py
exit code: 0   time: 3.33 s
--- stdout ---
consistencies: [0.622 0.503 0.617 0.656 0.539 0.69  0.664 0.177 0.    0.203 0.529 0.776
 0.544 0.698 0.198 0.724 0.018 0.638 0.474 0.422] weights: [6.710e-02 4.380e-02 6.600e-02 7.460e-02 5.040e-02 8.250e-02 7.640e-02
 5.400e-03 0.000e+00 7.200e-03 4.840e-02 1.044e-01 5.130e-02 8.440e-02
 6.800e-03 9.080e-02 1.000e-04 7.050e-02 3.890e-02 3.080e-02]
consistencies: [0.146 0.208 0.51  0.013 0.609 0.268 0.062 0.372 0.677 0.357 0.104 0.276
 0.37  0.057 0.203 0.365 0.596 0.451 0.031 0.661] weights: [7.300e-03 1.500e-02 9.000e-02 1.000e-04 1.283e-01 2.480e-02 1.300e-03
 4.790e-02 1.583e-01 4.400e-02 3.700e-03 2.630e-02 4.720e-02 1.100e-03
 1.430e-02 4.590e-02 1.228e-01 7.010e-02 3.000e-04 1.511e-01]
consistencies: [0.727 0.354 0.365 0.628 0.396 0.206 0.    0.68  0.438 0.206 0.221 0.
 0.69  0.458 0.635 0.299 0.651 0.089 0.599 0.432] weights: [0.1233 0.0293 0.031  0.092  0.0366 0.0099 0.     0.1079 0.0447 0.0099
 0.0114 0.     0.1112 0.0491 0.0943 0.021  0.099  0.0018 0.0838 0.0437]
consistencies: [0.008 0.68  0.625 0.201 0.018 0.003 0.492 0.698 0.56  0.07  0.5   0.208
 0.    0.185 0.615 0.292 0.    0.273 0.013 0.109] weights: [0.000e+00 1.639e-01 1.386e-01 1.430e-02 1.000e-04 0.000e+00 8.600e-02
 1.728e-01 1.112e-01 1.800e-03 8.870e-02 1.540e-02 0.000e+00 1.210e-02
 1.340e-01 3.020e-02 0.000e+00 2.650e-02 1.000e-04 4.200e-03]
consistencies: [0.526 0.445 0.464 0.224 0.349 0.156 0.102 0.19  0.669 0.49  0.005 0.008
 0.521 0.367 0.003 0.401 0.089 0.617 0.    0.294] weights: [0.1039 0.0745 0.0807 0.0188 0.0457 0.0092 0.0039 0.0136 0.1682 0.09
 0.     0.     0.1019 0.0506 0.     0.0604 0.0029 0.1431 0.     0.0325]
consistencies: [0.008 0.763 0.117 0.026 0.539 0.221 0.38  0.505 0.622 0.474 0.544 0.479
 0.013 0.63  0.38  0.008 0.474 0.122 0.107 0.299] weights: [0.000e+00 1.735e-01 4.100e-03 2.000e-04 8.660e-02 1.460e-02 4.310e-02
 7.600e-02 1.154e-01 6.690e-02 8.830e-02 6.840e-02 1.000e-04 1.183e-01
 4.310e-02 0.000e+00 6.690e-02 4.500e-03 3.400e-03 2.670e-02]
consistencies: [0.344 0.768 0.531 0.159 0.711 0.232 0.732 0.193 0.62  0.562 0.63  0.
 0.453 0.56  0.06  0.349 0.031 0.672 0.622 0.669] weights: [0.0228 0.114  0.0545 0.0049 0.0976 0.0104 0.1034 0.0072 0.0742 0.0611
 0.0767 0.     0.0397 0.0606 0.0007 0.0235 0.0002 0.0872 0.0748 0.0865]
consistencies: [0.49  0.161 0.406 0.549 0.049 0.07  0.013 0.003 0.648 0.562 0.521 0.089
 0.047 0.768 0.378 0.016 0.047 0.122 0.013 0.693] weights: [8.020e-02 8.700e-03 5.520e-02 1.010e-01 8.000e-04 1.700e-03 1.000e-04
 0.000e+00 1.407e-01 1.059e-01 9.080e-02 2.600e-03 7.000e-04 1.975e-01
 4.770e-02 1.000e-04 7.000e-04 5.000e-03 1.000e-04 1.606e-01]
consistencies: [0.154 0.62  0.451 0.602 0.042 0.37  0.461 0.172 0.01  0.568 0.651 0.469
 0.362 0.388 0.456 0.034 0.029 0.638 0.312 0.432] weights: [0.0067 0.1097 0.058  0.1033 0.0005 0.039  0.0607 0.0084 0.     0.092
 0.121  0.0627 0.0374 0.043  0.0593 0.0003 0.0002 0.1162 0.0279 0.0534]
{'rqa': 0.8032407407407407, 'mean': 0.8032407407407407}
elapsed 3.261563539505005

```

## score Weight vote_links maps by squared 200-vs-400 retraining consistency

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    Ws, a_tr, b_tr, cs = [], [], [], []
    for i in range(maps):
        s = 1000 * seed + i
        W200 = train_map(Ztr, s, size, passes=passes)
        W400 = train_map(Ztr, s, size, passes=400)
        a200 = dist(Ztr, W200).argmin(1)
        a400 = dist(Ztr, W400).argmin(1)
        cs.append(float(np.mean(a200 == a400)))
        Ws.append(W200)
        a_tr.append(a200)
        b_tr.append(dist(Zte, W200).argmin(1))
    w = np.array(cs) ** 2
    w = w / w.sum()
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W, a, b = Ws[i], a_tr[i], b_tr[i]
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += w[i] * Q[np.ix_(a, a)]
        T += w[i] * Q[np.ix_(b, a)]
    wv, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / wv)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8831, best so far 0.8872 on the same seeds: -0.0041 (standard error 0.0016; children better / worse: 2 / 11)
  rqa       0.8044  (-0.0064)
  autocorr  0.9618  (-0.0017)
time 4.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built vote_links with maps weighted by squared 200-vs-400-pass retraining consistency (c_i^2 normalized), all other steps unchanged. Full scorer: mean 0.8831 vs best 0.8872 (-0.0041, below the 0.005 threshold), rqa 0.8044 (-0.0064), autocorr 0.9618 (-0.0017). No improvement. Likely reason (guess, untested): raw node-index agreement between 200- and 400-pass maps is a poor stability proxy — many maps had near-zero consistency, so c^2 effectively discarded many maps and reduced the ensemble diversity that made uniform voting work, rather than selecting genuinely better maps.
