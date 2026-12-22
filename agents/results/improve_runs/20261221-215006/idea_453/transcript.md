# Symmetric normalization before spectral reading

After the 30-map ensemble produces the averaged co-association matrix C (432×432), compute the symmetrically normalized similarity S_sym = D^{-1/2} C D^{-1/2} where D is the diagonal matrix of row sums of C. Feed S_sym (row-normalized) instead of row-normalized C into the spectral embedding and k-means reading. This is a standard technique in spectral clustering that prevents high-degree rows from dominating the embedding.

Why: Row-normalized C lets rows with many strong links (e.g., a segment near a group center) dominate the spectral embedding, while the symmetric form equalizes each row's influence. This should sharpen the 7-group boundary, particularly on the weaker feature sets where link strength varies more.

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

## run_python Time one call of the symmetric-normalization variant and check it runs

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, kmeans, unit_rows, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        S += C[np.ix_(a, a)]
        T += C[np.ix_(b, a)]
    S /= maps
    T /= maps
    ds = np.sqrt(np.maximum(S.sum(1), 1e-12))
    M = S / ds[:, None] / ds            # one symmetric normalization at the end
    w, U = np.linalg.eigh(M)
    w, U = w[-GROUPS:], U[:, -GROUPS:]
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    dt = np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None]
    V = unit_rows(T / dt / ds @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t = time.time()
X, y, ch = load("autocorr")
te = folds(ch, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time() - t, 1), "groups", len(set(gtr.tolist()) | set(gte.tolist())))
# sanity: determinism
g2 = cluster(Ztr, Zte, 1)[0]
print("deterministic:", np.array_equal(gtr, g2))

```

```
script: scripts/step01.py
exit code: 0   time: 3.73 s
--- stdout ---
time 1.9 groups 7
deterministic: True

```

## run_python Compare symmetric-normalization variant vs current best on autocorr, seed 1

```python
import numpy as np
from movement_lab import score, vote_links

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        S += C[np.ix_(a, a)]
        T += C[np.ix_(b, a)]
    S /= maps
    T /= maps
    ds = np.sqrt(np.maximum(S.sum(1), 1e-12))
    M = S / ds[:, None] / ds
    w, U = np.linalg.eigh(M)
    w, U = w[-GROUPS:], U[:, -GROUPS:]
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    dt = np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None]
    V = unit_rows(T / dt / ds @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

from movement_lab import train_map, dist, links, kmeans, unit_rows, GROUPS

best = lambda Ztr, Zte, seed: vote_links(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3), seed, maps=30, size=8, passes=100)

print("sym  :", score(cluster, sets=("autocorr",), seeds=(1,)))
print("best :", score(best, sets=("autocorr",), seeds=(1,)))

```

```
script: scripts/step02.py
exit code: 0   time: 18.83 s
--- stdout ---
sym  : {'autocorr': 0.9074074074074074, 'mean': 0.9074074074074074}
best : {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}

```

## run_python Compare on rqa and mix, seeds 1-2, before spending a score call

```python
import numpy as np
from movement_lab import score, vote_links, train_map, dist, links, kmeans, unit_rows, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        S += C[np.ix_(a, a)]
        T += C[np.ix_(b, a)]
    S /= maps
    T /= maps
    ds = np.sqrt(np.maximum(S.sum(1), 1e-12))
    M = S / ds[:, None] / ds
    w, U = np.linalg.eigh(M)
    w, U = w[-GROUPS:], U[:, -GROUPS:]
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    dt = np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None]
    V = unit_rows(T / dt / ds @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

best = lambda Ztr, Zte, seed: vote_links(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3), seed, maps=30, size=8, passes=100)

for s in ("rqa", "mix"):
    print(s, "sym :", score(cluster, sets=(s,), seeds=(1, 2)))
    print(s, "best:", score(best, sets=(s,), seeds=(1, 2)))

```

```
script: scripts/step03.py
exit code: 0   time: 64.8 s
--- stdout ---
rqa sym : {'rqa': 0.6273148148148148, 'mean': 0.6273148148148148}
rqa best: {'rqa': 0.6400462962962963, 'mean': 0.6400462962962963}
mix sym : {'mix': 0.9780092592592593, 'mean': 0.9780092592592593}
mix best: {'mix': 0.9780092592592593, 'mean': 0.9780092592592593}

```

## score Raw co-association averaged over 30 maps, single symmetric normalization D^-1/2 C D^-1/2 before spectral embedding (instead of per-map normalization + re-normalization in top_vectors)

```python
import numpy as np
from movement_lab import train_map, dist, links, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    """30-map ensemble, but the co-association matrix is averaged raw and
    symmetrically normalized once (D^-1/2 C D^-1/2) before the spectral reading."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        S += C[np.ix_(a, a)]
        T += C[np.ix_(b, a)]
    S /= maps
    T /= maps
    ds = np.sqrt(np.maximum(S.sum(1), 1e-12))
    M = S / ds[:, None] / ds
    w, U = np.linalg.eigh(M)
    w, U = w[-GROUPS:], U[:, -GROUPS:]
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    dt = np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None]
    V = unit_rows(T / dt / ds @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8921, best so far 0.8944 on the same seeds: -0.0023 (standard error 0.0012; children better / worse: 7 / 17)
  rqa       0.6262  (-0.0116)
  autocorr  0.9086  (+0.0023)
  spectr    0.9826  (+0.0012)
  mix       0.9769  (-0.0012)
  tsfresh   0.9664  (-0.0023)
time 24.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: a variant of the 30-map vote_links ensemble where the co-association matrix C is accumulated raw (no per-map normalization), averaged, and symmetrically normalized once (S_sym = D^{-1/2} C D^{-1/2}) before the spectral embedding and k-means reading, with the test rows projected into the same space (Nyström-style, mirrored formula). Local checks: autocorr +0.009 (seed 1), rqa -0.013 (seeds 1-2), mix identical. Full score: mean 0.8921 vs best 0.8944 (-0.0023, SE 0.0012), worse on 17 of 27... rather worse on 17 children, better on 7; rqa dropped -0.0116 while the idea predicted gains on the weak sets — the opposite happened. Conclusion: the idea does not help; it is slightly worse and I will not rescue it. Most likely reason: vote_links already symmetrically normalizes each map's contribution (Q = D^{-1/2} C D^{-1/2}) before summing, and top_vectors normalizes again, so the ensemble effectively equalizes map influence; averaging raw C instead lets high-link-mass maps and rows dominate the embedding, and the single final normalization no longer balances them — this hits hardest on rqa, where link strength varies most (guess, consistent with the observed rqa drop but not directly tested).
