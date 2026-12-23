# Every group gets its own width

Keep everything up to agree(), it gives the starting groups of the training rows. Then compute units(Ztr, groups) with these groups, keep only the 6 to 8 directions of Ztr @ A with the largest r, and refine the groups there with a Gaussian mixture: for every group g the share n_g, the mean m_g and the scatter P_g = 0.5 * own scatter of g + 0.5 * common scatter inside all groups. Every training row gets the probabilities p_g proportional to n_g * det(P_g)^(-1/2) * exp(-0.5 * (y - m_g)' inv(P_g) (y - m_g)), n_g, m_g and P_g are computed again with these probabilities as weights, and this is repeated 10 to 20 times. The final group of a training row and of a new row is the one with the largest p_g; so the new rows are no longer placed by the nearest small centre and the vote, but by the density of the seven groups.

Why: The last builder found with labels that half own and half common scatter gives 0.959 in rqa and 0.983 in autocorr, clearly more than one common scatter: bench jumping is wide and shuttle run narrow, so a border halfway between the centres hands bench jumps to their narrow neighbours. Soft probabilities also keep the border rows from distorting the means and the scatter.

## run_python time of one fold, scorer source, does the new step run

```python
"""Time of one fold, source of the scorer, and a store of the groups before the new step."""
import inspect
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import movement_lab as ml
import own_width as ow

HERE = os.path.dirname(os.path.abspath(__file__))


def job(args):
    name, seed, f = args
    X, y, child = ml.load(name)
    te = np.asarray(ml.folds(child, seed)[f])
    tr = np.setdiff1d(np.arange(len(X)), te)
    Ztr, Zte = ml.standardize(X[tr], X[te])
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T, Y, Yte = ow.second_round(Ztr, Zte, seed)
    A, B = ow.many_cuts(*ow.space(S, T), Y, seed)
    a, b = ow.agree(A, B)
    return name, seed, f, Ztr, Zte, y[tr], y[te], a, b, A, B


if __name__ == "__main__":
    for f in (ml.score, ml.hits, ml.name_groups, ml.standardize, ml.folds, ml.load):
        print(inspect.getsource(f))
    print("cores", os.cpu_count(), len(os.sched_getaffinity(0)))
    t = time.time()
    r = job(("rqa", 1, 0))
    one = time.time() - t
    print("one fold: %.1f s" % one, "rows", r[3].shape, r[4].shape, "groups", len(np.unique(r[7])))
    t = time.time()
    a, b = ow.refine(r[3], r[4], r[7])
    print("new step: %.3f s, rows moved %d, groups %d" % (time.time() - t, (a != r[7]).sum(), len(np.unique(a))))

```

```
script: scripts/step01.py
exit code: 0   time: 1.84 s
--- stdout ---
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

def hits(gtr, gte, ytr, yte):
    """True for every test row whose group carries its task's name."""
    gtr, gte = np.asarray(gtr).astype(int), np.asarray(gte).astype(int)
    if len(gtr) != len(ytr) or len(gte) != len(yte):
        raise ValueError("cluster() must return one group for every row")
    if len(set(gtr) | set(gte)) > GROUPS or min(gtr.min(), gte.min()) < 0:
        raise ValueError(f"at most {GROUPS} groups, numbered from 0")
    name = np.append(name_groups(gtr, ytr), np.zeros(GROUPS, int))     # a group without training rows is wrong
    return name[np.minimum(gte, len(name) - 1)] == yte

def name_groups(groups, y):
    """The most frequent task of every group (ties: the lower number)."""
    T = np.zeros((int(max(groups)) + 1, 8), int)
    np.add.at(T, (groups, y), 1)
    return T[:, 1:].argmax(1) + 1

def standardize(A, B):
    """Both parts scaled with the mean and sd of A (the training part)."""
    mu, sd = A.mean(0), A.std(0, ddof=1)
    sd[~np.isfinite(sd) | (sd == 0)] = 1
    return np.ascontiguousarray((A - mu) / sd), np.ascontiguousarray((B - mu) / sd)

def folds(child, seed, k=9):
    """k lists of rows; the children are dealt to the folds, so no child is in two of them."""
    names = list(dict.fromkeys(child))
    fold = {names[c]: i % k for i, c in enumerate(RRandom(seed).shuffled(len(names)))}
    f = np.array([fold[c] for c in child])
    return [np.where(f == i)[0] for i in range(k)]

def load(name, path=None):
    """(X, y, child) of one feature set: X (n x 27), y task 1..7, child names."""
    if path is None:
        path = next(p for p in ("movement_dev.npz", os.path.join(HERE, "movement_dev.npz"),
                                os.path.join(HERE, "data", "movement_dev.npz")) if os.path.exists(p))
    with np.load(path) as f:
        return f["X_" + name], f["y"], f["child"]

cores 2 2
one fold: 1.7 s rows (384, 27) (48, 27) groups 7
new step: 0.004 s, rows moved 3, groups 7

```

## run_python store the starting groups on other seeds and compare mixture settings

```python
"""Stores the groups before the new step for seeds 3 to 7 (rqa, autocorr) and tries the new step."""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import movement_lab as ml
import own_width as ow

STORE = "/home/claude/desks/opus/idea_109/store.npy"


def job(args):
    name, seed, f = args
    X, y, child = ml.load(name)
    te = np.asarray(ml.folds(child, seed)[f])
    tr = np.setdiff1d(np.arange(len(X)), te)
    Ztr, Zte = ml.standardize(X[tr], X[te])
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T, Y, Yte = ow.second_round(Ztr, Zte, seed)
    U, V = ow.space(S, T)
    A, B = ow.many_cuts(U, V, Y, seed)
    a, b = ow.agree(A, B)
    return dict(name=name, seed=seed, fold=f, Ztr=Ztr, Zte=Zte, ytr=y[tr], yte=y[te], a=a, b=b, A=A, B=B,
                U=U, V=V, tr=tr, te=te)


def acc(rows, new):
    out = {}
    for name in ("rqa", "autocorr"):
        out[name] = np.mean([ml.hits(*new(r), r["ytr"], r["yte"]).mean() for r in rows if r["name"] == name])
    return out


if __name__ == "__main__":
    t = time.time()
    todo = [(n, s, f) for s in range(3, 8) for n in ("rqa", "autocorr") for f in range(9)]
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(job, todo, chunksize=2))
    np.save(STORE, np.array(rows, dtype=object), allow_pickle=True)
    print("%.0f s, %d folds" % (time.time() - t, len(rows)))
    base = acc(rows, lambda r: (r["a"], r["b"]))
    print("base              rqa %.4f autocorr %.4f mean %.4f" % (base["rqa"], base["autocorr"], sum(base.values()) / 2))
    for D in (6, 8, 27):
        for rounds in (0, 15):
            for own in (0.0, 0.5):
                r = acc(rows, lambda r: ow.refine(r["Ztr"], r["Zte"], np.unique(r["a"], return_inverse=True)[1], own, D, rounds))
                print("D %2d rounds %2d own %.2f  rqa %.4f autocorr %.4f mean %.4f" % (D, rounds, own, r["rqa"], r["autocorr"], sum(r.values()) / 2))

```

```
script: scripts/step02.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python store the starting groups on other seeds (with a time limit) and compare mixture settings

```python
"""Stores the groups before the new step for other seeds (rqa, autocorr) and tries the new step."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import movement_lab as ml
import own_width as ow

STORE = "/home/claude/desks/opus/idea_109/store"
LIMIT = 92
START = time.time()


def path(name, seed, f):
    return "%s/%s_%d_%d.npy" % (STORE, name, seed, f)


def job(args):
    name, seed, f, start = args
    if os.path.exists(path(name, seed, f)) or time.time() - start > LIMIT:
        return 0
    X, y, child = ml.load(name)
    te = np.asarray(ml.folds(child, seed)[f])
    tr = np.setdiff1d(np.arange(len(X)), te)
    Ztr, Zte = ml.standardize(X[tr], X[te])
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T, Y, Yte = ow.second_round(Ztr, Zte, seed)
    U, V = ow.space(S, T)
    A, B = ow.many_cuts(U, V, Y, seed)
    a, b = ow.agree(A, B)
    r = dict(name=name, seed=seed, fold=f, Ztr=Ztr, Zte=Zte, ytr=y[tr], yte=y[te], a=a, b=b, A=A, B=B,
             U=U, V=V, tr=tr, te=te)
    np.save(path(name, seed, f), np.array([r], dtype=object), allow_pickle=True)
    return 1


def stored(seeds=range(20), names=("rqa", "autocorr")):
    """All complete seeds (both sets, nine folds)."""
    out = []
    for s in seeds:
        files = [path(n, s, f) for n in names for f in range(9)]
        if all(os.path.exists(p) for p in files):
            out += [np.load(p, allow_pickle=True)[0] for p in files]
    return out


def acc(rows, new):
    return {name: np.mean([ml.hits(*new(r), r["ytr"], r["yte"]).mean() for r in rows if r["name"] == name])
            for name in ("rqa", "autocorr")}


if __name__ == "__main__":
    os.makedirs(STORE, exist_ok=True)
    todo = [(n, s, f, START) for s in range(3, 9) for n in ("rqa", "autocorr") for f in range(9)]
    with ProcessPoolExecutor(2) as pool:
        made = sum(pool.map(job, todo, chunksize=1))
    rows = stored()
    print("%.0f s, %d folds made, seeds complete: %s" % (time.time() - START, made, sorted({r["seed"] for r in rows})))
    base = acc(rows, lambda r: (r["a"], r["b"]))
    print("base                      rqa %.4f autocorr %.4f mean %.4f" % (base["rqa"], base["autocorr"], sum(base.values()) / 2))
    for D in (6, 8, 27):
        for rounds in (0, 15):
            for own in (0.0, 0.5):
                r = acc(rows, lambda r: ow.refine(r["Ztr"], r["Zte"], np.unique(r["a"], return_inverse=True)[1], own, D, rounds))
                print("D %2d rounds %2d own %.2f  rqa %.4f autocorr %.4f mean %.4f" % (D, rounds, own, r["rqa"], r["autocorr"], sum(r.values()) / 2))

```

```
script: scripts/step03.py
exit code: 0   time: 95.77 s
--- stdout ---
93 s, 56 folds made, seeds complete: [3, 4, 5]
base                      rqa 0.9167 autocorr 0.9784 mean 0.9475
D  6 rounds  0 own 0.00  rqa 0.9313 autocorr 0.9761 mean 0.9537
D  6 rounds  0 own 0.50  rqa 0.9321 autocorr 0.9784 mean 0.9552
D  6 rounds 15 own 0.00  rqa 0.9352 autocorr 0.9730 mean 0.9541
D  6 rounds 15 own 0.50  rqa 0.9336 autocorr 0.9792 mean 0.9564
D  8 rounds  0 own 0.00  rqa 0.9313 autocorr 0.9761 mean 0.9537
D  8 rounds  0 own 0.50  rqa 0.9336 autocorr 0.9799 mean 0.9568
D  8 rounds 15 own 0.00  rqa 0.9344 autocorr 0.9715 mean 0.9529
D  8 rounds 15 own 0.50  rqa 0.9306 autocorr 0.9807 mean 0.9556
D 27 rounds  0 own 0.00  rqa 0.9336 autocorr 0.9792 mean 0.9564
D 27 rounds  0 own 0.50  rqa 0.9236 autocorr 0.9869 mean 0.9552
D 27 rounds 15 own 0.00  rqa 0.9375 autocorr 0.9776 mean 0.9576
D 27 rounds 15 own 0.50  rqa 0.9259 autocorr 0.9861 mean 0.9560

```

## run_python share of own scatter, number of directions, one width factor per group

```python
"""Which share of own scatter, how many directions, one width factor per group? Seeds 3 to 5."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import movement_lab as ml
import own_width as ow
import sys
sys.path.insert(0, "/home/claude/desks/opus/idea_109")
from store import stored


def model(Y, P, own, volume):
    """Share, mean, scatter. volume: the common scatter is first scaled to the width of the group."""
    n = P.sum(0)
    m = P.T @ Y / n[:, None]
    O = np.stack([(P[:, [g]] * (Y - m[g])).T @ (Y - m[g]) / n[g] for g in range(len(n))])
    C = (n[:, None, None] * O).sum(0) / n.sum()
    if volume:
        I = np.linalg.inv(C)
        size = np.array([(I * o).sum() / len(C) for o in O])
        for _ in range(5):                                            # common shape given the widths
            C = (n[:, None, None] * O / size[:, None, None]).sum(0) / n.sum()
            I = np.linalg.inv(C)
            size = np.array([(I * o).sum() / len(C) for o in O])
        target = size[:, None, None] * C
    else:
        target = np.repeat(C[None], len(n), 0)
    return n / n.sum(), m, own * O + (1 - own) * target


def em(Y, lab, own, rounds, volume):
    P = np.eye(7)[lab]
    P = P[:, P.sum(0) > 0]
    for _ in range(rounds):
        L = ow.density(Y, *model(Y, P, own, volume))
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
    return P, model(Y, P, own, volume)


def held_out(Y, P, own, volume, parts=8):
    """Log-likelihood of rows that were left out of the scatter (probabilities kept)."""
    order = np.random.default_rng(0).permutation(len(Y))
    s = 0.0
    for q in range(parts):
        out = order[q::parts]
        keep = np.setdiff1d(order, out)
        L = ow.density(Y[out], *model(Y[keep], P[keep], own, volume))
        s += np.log(np.exp(L - L.max(1, keepdims=True)).sum(1)).sum() + L.max(1).sum()
    return s


GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)


def variants(r):
    lab = np.unique(r["a"], return_inverse=True)[1]
    out = {"base": (r["a"], r["b"])}
    A = ow.units(r["Ztr"], lab)[0]
    for D in (6, 27):
        Y, V = r["Ztr"] @ A[:, -D:], r["Zte"] @ A[:, -D:]
        for volume in (False, True):
            logs = []
            for own in (0.0, 0.1, 0.25, 0.5):
                P, M = em(Y, lab, own, 15, volume)
                out["D%02d vol%d own%.2f" % (D, volume, own)] = ow.density(Y, *M).argmax(1), ow.density(V, *M).argmax(1)
            P, M = em(Y, lab, 0.2, 5, volume)
            best = max(GRID, key=lambda o: held_out(Y, P, o, volume))
            P, M = em(Y, lab, best, 15, volume)
            out["D%02d vol%d chosen " % (D, volume)] = ow.density(Y, *M).argmax(1), ow.density(V, *M).argmax(1)
            out["_D%02d vol%d" % (D, volume)] = best
    res = {}
    for k, v in out.items():
        if k[0] == "_":
            res[k] = v
        else:
            res[k] = (ml.hits(v[0], v[1], r["ytr"], r["yte"]).mean(), ml.hits(v[0], v[0], r["ytr"], r["ytr"]).mean())
    return r["name"], res


if __name__ == "__main__":
    t = time.time()
    rows = stored()
    with ProcessPoolExecutor(2) as pool:
        got = list(pool.map(variants, rows, chunksize=2))
    print("%.0f s, folds %d" % (time.time() - t, len(rows)))
    print("%-22s %7s %7s %7s | training rows %7s %7s" % ("", "rqa", "autoc", "mean", "rqa", "autoc"))
    for k in got[0][1]:
        if k[0] == "_":
            print(k, {n: np.round(np.mean([g[1][k] for g in got if g[0] == n]), 2) for n in ("rqa", "autocorr")})
            continue
        te = [np.mean([g[1][k][0] for g in got if g[0] == n]) for n in ("rqa", "autocorr")]
        tr = [np.mean([g[1][k][1] for g in got if g[0] == n]) for n in ("rqa", "autocorr")]
        print("%-22s %.4f  %.4f  %.4f |               %.4f  %.4f" % (k, *te, np.mean(te), *tr))

```

```
script: scripts/step04.py
exit code: 0   time: 15.12 s
--- stdout ---
15 s, folds 54
                           rqa   autoc    mean | training rows     rqa   autoc
base                   0.9167  0.9784  0.9475 |               0.9301  0.9819
D06 vol0 own0.00       0.9352  0.9730  0.9541 |               0.9382  0.9787
D06 vol0 own0.10       0.9321  0.9753  0.9537 |               0.9384  0.9796
D06 vol0 own0.25       0.9321  0.9761  0.9541 |               0.9378  0.9806
D06 vol0 own0.50       0.9336  0.9792  0.9564 |               0.9363  0.9808
D06 vol0 chosen        0.9298  0.9792  0.9545 |               0.9334  0.9808
_D06 vol0 {'rqa': np.float64(0.7), 'autocorr': np.float64(0.61)}
D06 vol1 own0.00       0.9352  0.9761  0.9556 |               0.9386  0.9808
D06 vol1 own0.10       0.9344  0.9761  0.9552 |               0.9382  0.9812
D06 vol1 own0.25       0.9344  0.9776  0.9560 |               0.9376  0.9810
D06 vol1 own0.50       0.9321  0.9784  0.9552 |               0.9362  0.9806
D06 vol1 chosen        0.9275  0.9792  0.9533 |               0.9354  0.9815
_D06 vol1 {'rqa': np.float64(0.7), 'autocorr': np.float64(0.62)}
D27 vol0 own0.00       0.9375  0.9776  0.9576 |               0.9382  0.9776
D27 vol0 own0.10       0.9398  0.9792  0.9595 |               0.9400  0.9803
D27 vol0 own0.25       0.9306  0.9823  0.9564 |               0.9367  0.9818
D27 vol0 own0.50       0.9259  0.9861  0.9560 |               0.9323  0.9821
D27 vol0 chosen        0.9259  0.9861  0.9560 |               0.9323  0.9821
_D27 vol0 {'rqa': np.float64(0.5), 'autocorr': np.float64(0.5)}
D27 vol1 own0.00       0.9275  0.9792  0.9533 |               0.9394  0.9821
D27 vol1 own0.10       0.9329  0.9815  0.9572 |               0.9385  0.9823
D27 vol1 own0.25       0.9267  0.9823  0.9545 |               0.9334  0.9823
D27 vol1 own0.50       0.9213  0.9853  0.9533 |               0.9303  0.9807
D27 vol1 chosen        0.9213  0.9853  0.9533 |               0.9303  0.9809
_D27 vol1 {'rqa': np.float64(0.5), 'autocorr': np.float64(0.49)}

```

## run_python units again inside the loop, rows judged without themselves, and the three easy sets

```python
"""Units computed again inside the loop, a row judged without itself, prior strength; and the
three easy sets with seed 3 (does the new step break them?)."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_109")
import movement_lab as ml
import own_width as ow
import store

EASY = ("spectr", "mix", "tsfresh")


def model(Y, P, own):
    n = P.sum(0)
    m = P.T @ Y / n[:, None]
    O = np.stack([(P[:, [g]] * (Y - m[g])).T @ (Y - m[g]) / n[g] for g in range(len(n))])
    C = (n[:, None, None] * O).sum(0) / n.sum()
    own = n / (n + own) if own >= 1 else np.full(len(n), own)          # own >= 1: strength of the prior in rows
    own = own[:, None, None]
    return n, m, own * O + (1 - own) * C, own.ravel()


def logs(Y, M, P=None):
    """Log of share times density. P: these are training rows with these probabilities, every
    row is judged by mean and scatter without itself."""
    n, m, C, own = M
    out = np.empty((len(Y), len(m)))
    for g in range(len(m)):
        E = Y - m[g]
        q = (E @ np.linalg.inv(C[g]) * E).sum(1)
        ld = np.linalg.slogdet(C[g])[1]
        s = n[g]
        if P is not None:
            p = P[:, g]
            s = np.maximum(n[g] - p, 1.0)
            c = np.minimum((own[g] * p / n[g] + (1 - own[g]) * p / n.sum()), 0.9 / np.maximum(q, 1e-9))
            q, ld = (n[g] / s) ** 2 * q / (1 - c * q), ld + np.log(1 - c * q)
        out[:, g] = np.log(s) - 0.5 * ld - 0.5 * q
    return out


def soft(L):
    P = np.exp(L - L.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def run(r, D, own, loops=1, rounds=15, alone=False):
    lab = np.unique(r["a"], return_inverse=True)[1]
    P = np.eye(lab.max() + 1)[lab]
    for _ in range(loops):
        hard = P.argmax(1)
        A = ow.units(r["Ztr"], np.unique(hard, return_inverse=True)[1])[0][:, -D:]
        Y, V = r["Ztr"] @ A, r["Zte"] @ A
        for _ in range(rounds):
            P = soft(logs(Y, model(Y, P, own), P if alone else None))
    M = model(Y, P, own)
    return soft(logs(Y, M, P if alone else None)), soft(logs(V, M))


CASES = {
    "D06 .50": dict(D=6, own=0.5),
    "D06 .50 loops": dict(D=6, own=0.5, loops=4, rounds=5),
    "D06 .50 alone": dict(D=6, own=0.5, alone=True),
    "D06 .50 loops alone": dict(D=6, own=0.5, loops=4, rounds=5, alone=True),
    "D27 .10": dict(D=27, own=0.1),
    "D27 .10 alone": dict(D=27, own=0.1, alone=True),
    "D27 .25 alone": dict(D=27, own=0.25, alone=True),
    "D27 .50 alone": dict(D=27, own=0.5, alone=True),
    "D27 prior 150": dict(D=27, own=150),
    "D27 prior 150 alone": dict(D=27, own=150, alone=True),
    "D27 prior 400": dict(D=27, own=400),
    "D27 prior 400 alone": dict(D=27, own=400, alone=True),
}


def variants(r):
    out = {"base": (r["a"], r["b"])}
    soft_ = {}
    for k, c in CASES.items():
        soft_[k] = run(r, **c)
        out[k] = [p.argmax(1) for p in soft_[k]]
    out["mean D06 .50 + D27 .10"] = [(p + q).argmax(1) for p, q in zip(soft_["D06 .50"], soft_["D27 .10"])]
    return r["name"], {k: (ml.hits(v[0], v[1], r["ytr"], r["yte"]).mean(), ml.hits(v[0], v[0], r["ytr"], r["ytr"]).mean())
                       for k, v in out.items()}


if __name__ == "__main__":
    t = time.time()
    with ProcessPoolExecutor(2) as pool:
        made = sum(pool.map(store.job, [(n, 3, f, time.time()) for n in EASY for f in range(9)], chunksize=1))
        print("%.0f s, easy folds made %d" % (time.time() - t, made))
        rows = store.stored()
        easy = [np.load(store.path(n, 3, f), allow_pickle=True)[0] for n in EASY for f in range(9)
                if os.path.exists(store.path(n, 3, f))]
        got = list(pool.map(variants, rows + easy, chunksize=2))
    print("%.0f s, folds %d" % (time.time() - t, len(got)))
    sets = ("rqa", "autocorr") + EASY
    print("%-24s %7s %7s %7s | %s | training rows %7s %7s" % ("", "rqa", "autoc", "mean", " ".join("%7s" % n for n in EASY), "rqa", "autoc"))
    for k in got[0][1]:
        te = [np.mean([g[1][k][0] for g in got if g[0] == n]) for n in sets]
        tr = [np.mean([g[1][k][1] for g in got if g[0] == n]) for n in sets]
        print("%-24s %.4f  %.4f  %.4f | %.4f  %.4f  %.4f |               %.4f  %.4f" % (k, te[0], te[1], np.mean(te[:2]), *te[2:], tr[0], tr[1]))

```

```
script: scripts/step05.py
exit code: 0   time: 56.73 s
--- stdout ---
46 s, easy folds made 27
57 s, folds 81
                             rqa   autoc    mean |  spectr     mix tsfresh | training rows     rqa   autoc
base                     0.9167  0.9784  0.9475 | 0.9977  0.9907  0.9907 |               0.9301  0.9819
D06 .50                  0.9336  0.9792  0.9564 | 0.9954  0.9907  0.9931 |               0.9363  0.9808
D06 .50 loops            0.9321  0.9784  0.9552 | 0.9954  0.9907  0.9931 |               0.9366  0.9805
D06 .50 alone            0.9352  0.9799  0.9576 | 0.9954  0.9907  0.9931 |               0.9366  0.9807
D06 .50 loops alone      0.9329  0.9792  0.9560 | 0.9954  0.9907  0.9931 |               0.9365  0.9801
D27 .10                  0.9398  0.9792  0.9595 | 0.9931  0.9884  0.9931 |               0.9400  0.9803
D27 .10 alone            0.9398  0.9792  0.9595 | 0.9931  0.9884  0.9931 |               0.9412  0.9775
D27 .25 alone            0.9375  0.9830  0.9603 | 0.9977  0.9931  0.9954 |               0.9387  0.9803
D27 .50 alone            0.9298  0.9846  0.9572 | 0.9931  0.9884  0.9977 |               0.9303  0.9816
D27 prior 150            0.9298  0.9823  0.9560 | 0.9977  0.9907  0.9977 |               0.9349  0.9818
D27 prior 150 alone      0.9360  0.9823  0.9591 | 0.9977  0.9907  0.9954 |               0.9382  0.9799
D27 prior 400            0.9398  0.9792  0.9595 | 0.9931  0.9884  0.9931 |               0.9393  0.9801
D27 prior 400 alone      0.9375  0.9792  0.9583 | 0.9931  0.9884  0.9931 |               0.9400  0.9777
mean D06 .50 + D27 .10   0.9375  0.9792  0.9583 | 0.9954  0.9884  0.9931 |               0.9393  0.9808

```

## run_python cleaned file gives the same start, seven groups, time and one seed

```python
"""The cleaned file: same starting groups as before, seven groups, time, one seed of the scorer."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import time

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_109")
import method
import movement_lab as ml
import store

rows = store.stored()
for r in (rows[0], rows[12]):
    t = time.time()
    S, Y = method.second_round(r["Ztr"], r["seed"])
    a = method.agree(method.many_cuts(method.space(S), Y, r["seed"]))
    print(r["name"], "same starting groups as before:", np.array_equal(a, r["a"]), "%.1f s" % (time.time() - t))


def end(r):
    lab = np.unique(r["a"], return_inverse=True)[1]
    A = method.units(r["Ztr"], lab)[0]
    groups, model = method.mixture(r["Ztr"] @ A, lab)
    return groups, method.density(r["Zte"] @ A, *model).argmax(1)


print("stored seeds", store.acc(rows, end))
print("groups", sorted({len(np.unique(end(r)[0])) for r in rows}))
t = time.time()
print("scorer, rqa, seed 1:", ml.score(method.cluster, sets=("rqa",), seeds=(1,), jobs=2), "%.0f s" % (time.time() - t))

```

```
script: scripts/step06.py
exit code: 0   time: 19.8 s
--- stdout ---
rqa same starting groups as before: True 1.7 s
autocorr same starting groups as before: True 1.7 s
stored seeds {'rqa': np.float64(0.9375), 'autocorr': np.float64(0.9830246913580247)}
groups [7]
scorer, rqa, seed 1: {'rqa': 0.9282407407407407, 'mean': 0.9282407407407407} 15 s

```

## score Gaussian mixture with own scatter (one quarter own, three quarters common) in all 27 directions, started from the voted groups; new rows go to the densest group

```python
"""Every group gets its own width.

Up to the vote of the 28 cuts nothing is new: two rounds of maps link the training rows, many
cuts of the links vote for seven groups. New is the end. These groups are only the start of a
Gaussian mixture in all 27 features: every group has a share, a mean and a scatter of its own,
which is pulled three quarters of the way to the common scatter (48 rows are too few for 27
directions). A training row is always judged without itself, so it cannot hold on to its old
group. A new row goes to the group with the largest share times density; it needs no map."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20
RUNS, SCALES, STARTS = 28, (16, 20, 24, 28, 32, 36, 40), 3
OWN, ROUNDS = 0.25, 15


def votes(Z, seed, maps=20, size=7, passes=200):
    """How much the maps link two rows."""
    Z = np.ascontiguousarray(Z)
    S = np.zeros((len(Z), len(Z)))
    for i in range(maps):
        W = train_map(Z, 1000 * seed + i, size, passes=passes)
        a = dist(Z, W).argmin(1)
        C = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        S += (C / d[:, None] / d)[np.ix_(a, a)] / maps
    return S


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


def second_round(Z, seed):
    """Votes of all maps and the rows in units of the scatter inside the groups."""
    S = votes(Z, seed)
    a = cut(space(S), seed)
    A, w = units(Z, merge(Z, a)[a])
    Y = Z @ A
    return S + votes(Y, seed, maps=10) + votes(Y * w, seed, maps=10), Y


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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, Y = second_round(Ztr, seed)
    lab = np.unique(agree(many_cuts(space(S), Y, seed)), return_inverse=True)[1]
    A = units(Ztr, lab)[0]
    groups, model = mixture(Ztr @ A, lab)
    return groups, density(Zte @ A, *model).argmax(1)

```

```
mean 0.9612, best so far 0.9523 on the same seeds: +0.0090 (standard error 0.0039; children better / worse: 20 / 7)
  rqa       0.9404  (+0.0122)
  autocorr  0.9821  (+0.0058)
time 188.9 s. Score calls left: 2.
```

## run_python what is still wrong, and is it the start or the mixture

```python
"""What is still wrong after the new step, and what limits it: the start, or the mixture itself?"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_109")
import method
import movement_lab as ml
import store

TASK = ["shuttle", "crawl", "cone", "ring", "position", "hoops", "bench"]
rows = store.stored()


def end(r, lab, rounds=15, own=0.25):
    lab = np.unique(lab, return_inverse=True)[1]
    A = method.units(r["Ztr"], lab)[0]
    Y, V = r["Ztr"] @ A, r["Zte"] @ A
    P = np.eye(lab.max() + 1)[lab]
    for _ in range(rounds):
        L = method.density(Y, *method.widths(Y, P, own), P, own)
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
    M = method.widths(Y, P, own)
    return method.density(Y, *M, P, own), method.density(V, *M), lab


for name in ("rqa", "autocorr"):
    part = [r for r in rows if r["name"] == name]
    T, sure_ok, sure_bad = np.zeros((7, 7)), [], []
    wrong = np.zeros((432, 2))
    for r in part:
        L, K, _ = end(r, r["a"])
        a, b = L.argmax(1), K.argmax(1)
        names = ml.name_groups(a, r["ytr"])
        np.add.at(T, (r["yte"] - 1, names[b] - 1), 1)
        gap = np.sort(K, 1)[:, -1] - np.sort(K, 1)[:, -2]
        ok = names[b] == r["yte"]
        sure_ok += list(gap[ok])
        sure_bad += list(gap[~ok])
        wrong[r["te"], 0] += ~ok
        wrong[r["te"], 1] += 1
    print("==", name, "rows: true task, columns: named group, percent of the task")
    print(" " * 10 + " ".join("%8s" % t for t in TASK))
    for t in range(7):
        print("%-10s" % TASK[t] + " ".join("%8.1f" % v for v in 100 * T[t] / T[t].sum()))
    print("gap between best and second group (log), quartiles: right", np.round(np.quantile(sure_ok, (.25, .5, .75)), 1),
          "wrong", np.round(np.quantile(sure_bad, (.25, .5, .75)), 1))
    print("rows always wrong", int((wrong[:, 0] == wrong[:, 1]).sum()), "sometimes", int(((wrong[:, 0] > 0) & (wrong[:, 0] < wrong[:, 1])).sum()))
    child = np.arange(432)
    for own in (0.0, 0.25, 0.5):
        known = np.mean([ml.hits(r["ytr"] - 1, end(r, r["ytr"], 0, own)[1].argmax(1), r["ytr"], r["yte"]).mean() for r in part])
        best = np.mean([ml.hits(*[x.argmax(1) for x in end(r, r["ytr"], 15, own)[:2]], r["ytr"], r["yte"]).mean() for r in part])
        ours = np.mean([ml.hits(*[x.argmax(1) for x in end(r, r["a"], 15, own)[:2]], r["ytr"], r["yte"]).mean() for r in part])
        print("own %.2f  labels known %.4f   mixture started from the labels %.4f   started from our groups %.4f" % (own, known, best, ours))

```

```
script: scripts/step07.py
exit code: 0   time: 8.59 s
--- stdout ---
== rqa rows: true task, columns: named group, percent of the task
           shuttle    crawl     cone     ring position    hoops    bench
shuttle       98.1      0.0      0.0      0.0      0.0      0.0      1.9
crawl          0.0     94.4      0.6      0.0      0.0      4.6      0.3
cone           3.7      0.0     90.7      5.6      0.0      0.0      0.0
ring           0.0      0.0      0.0    100.0      0.0      0.0      0.0
position       0.0      0.0      0.0      0.6     98.8      0.6      0.0
hoops          0.0      0.0      0.0      2.5      0.0     97.5      0.0
bench         11.1      0.0     12.3      0.6      0.0      0.0     75.9
gap between best and second group (log), quartiles: right [13.3 20.6 29.4] wrong [ 3.1  6.1 12.3]
rows always wrong 24 sometimes 9
own 0.00  labels known 0.9498   mixture started from the labels 0.9421   started from our groups 0.9375
own 0.25  labels known 0.9545   mixture started from the labels 0.9414   started from our groups 0.9375
own 0.50  labels known 0.9560   mixture started from the labels 0.9375   started from our groups 0.9298
== autocorr rows: true task, columns: named group, percent of the task
           shuttle    crawl     cone     ring position    hoops    bench
shuttle       98.1      0.0      0.0      0.0      0.0      0.0      1.9
crawl          0.0     98.5      0.6      0.0      0.9      0.0      0.0
cone           0.0      0.0     98.1      1.9      0.0      0.0      0.0
ring           0.0      0.0      0.0    100.0      0.0      0.0      0.0
position       0.0      0.0      0.0      0.0    100.0      0.0      0.0
hoops          0.0      0.0      0.0      6.8      0.0     93.2      0.0
bench          0.0      0.0      0.0      0.0      0.0      0.0    100.0
gap between best and second group (log), quartiles: right [14.9 20.5 29.8] wrong [2.8 4.4 7.3]
rows always wrong 6 sometimes 2
own 0.00  labels known 0.9815   mixture started from the labels 0.9761   started from our groups 0.9761
own 0.25  labels known 0.9846   mixture started from the labels 0.9830   started from our groups 0.9830
own 0.50  labels known 0.9838   mixture started from the labels 0.9846   started from our groups 0.9846

```

## run_python diagnosis: how good can the density rule get with known labels

```python
"""How good can the new step get at all? The same density rule with known labels, for other forms
of the 27 values and for rules without Gaussians. Only a diagnosis, nothing goes into the method."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import time

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_109")
import method
import movement_lab as ml
import store

rows = store.stored()
data = {n: ml.load(n) for n in ("rqa", "autocorr")}
eye = np.eye(7)


def raw(r):
    X, y, _ = data[r["name"]]
    return ml.standardize(X[r["tr"]], X[r["te"]])


def gauss(Z, V, y, own):
    M = method.widths(Z, eye[y], own)
    return method.density(V, *M).argmax(1)


def white(Z, V, y):
    A = method.units(Z, y)[0]
    return Z @ A, V @ A


def ridge(Z, V, y, h, lam=0.3):
    k = lambda a, b: np.exp(-((a[:, None] - b[None]) ** 2).sum(2) / (2 * h * h * a.shape[1]))
    return (k(V, Z) @ np.linalg.solve(k(Z, Z) + lam * np.eye(len(Z)), eye[y] - 1 / 7)).argmax(1)


def near(Z, V, y, k):
    d = ((V[:, None] - Z[None]) ** 2).sum(2)
    return eye[y][np.argsort(d, 1)[:, :k]].sum(1).argmax(1)


def parzen(Z, V, y, h):
    d = -((V[:, None] - Z[None]) ** 2).sum(2) / (2 * h * h)
    out = [np.logaddexp.reduce(d[:, y == g], axis=1) for g in range(7)]
    return np.stack(out, 1).argmax(1)


FORM = {
    "clip 2": lambda Z: np.clip(Z, -2, 2),
    "no clip": lambda Z: Z,
    "clip 1.5": lambda Z: np.clip(Z, -1.5, 1.5),
    "tanh": np.tanh,
    "root": lambda Z: np.sign(Z) * np.sqrt(np.abs(Z)),
}
res = {}
t = time.time()
for r in rows:
    y = r["ytr"] - 1
    Z0, V0 = raw(r)
    def put(k, p):
        res.setdefault(k, {}).setdefault(r["name"], []).append((p == r["yte"] - 1).mean())
    for f, g in FORM.items():
        Z, V = g(Z0), g(V0)
        put("gauss own .00, " + f, gauss(Z, V, y, 0.0))
        put("gauss own .25, " + f, gauss(Z, V, y, 0.25))
    Z, V = FORM["clip 2"](Z0), FORM["clip 2"](V0)
    A, B = white(Z, V, y)
    for D in (6, 27):
        a, b = A[:, -D:], B[:, -D:]
        for h in (0.7, 1.4):
            put("kernel ridge, D %d h %.1f" % (D, h), ridge(a, b, y, h))
        for k in (5, 15):
            put("neighbours, D %d k %d" % (D, k), near(a, b, y, k))
        put("parzen, D %d h 0.7" % D, parzen(a, b, y, 0.7))
        put("parzen, D %d h 1.0" % D, parzen(a, b, y, 1.0))
    for h in (0.7, 1.4):
        put("kernel ridge on the 27 values h %.1f" % h, ridge(Z, V, y, h))
    Q, R = np.hstack([Z, 0.5 * Z ** 2]), np.hstack([V, 0.5 * V ** 2])
    put("gauss own .00, values and squares", gauss(Q, R, y, 0.0))
print("%.0f s" % (time.time() - t))
for k, v in res.items():
    print("%-38s rqa %.4f  autocorr %.4f" % (k, np.mean(v["rqa"]), np.mean(v["autocorr"])))

```

```
script: scripts/step08.py
exit code: 0   time: 4.17 s
--- stdout ---
4 s
gauss own .00, clip 2                  rqa 0.9498  autocorr 0.9815
gauss own .25, clip 2                  rqa 0.9545  autocorr 0.9846
gauss own .00, no clip                 rqa 0.9568  autocorr 0.9815
gauss own .25, no clip                 rqa 0.9630  autocorr 0.9838
gauss own .00, clip 1.5                rqa 0.9444  autocorr 0.9738
gauss own .25, clip 1.5                rqa 0.9475  autocorr 0.9815
gauss own .00, tanh                    rqa 0.9390  autocorr 0.9653
gauss own .25, tanh                    rqa 0.9360  autocorr 0.9684
gauss own .00, root                    rqa 0.9221  autocorr 0.9653
gauss own .25, root                    rqa 0.9213  autocorr 0.9630
kernel ridge, D 6 h 0.7                rqa 0.9637  autocorr 0.9861
kernel ridge, D 6 h 1.4                rqa 0.9630  autocorr 0.9823
neighbours, D 6 k 5                    rqa 0.9452  autocorr 0.9807
neighbours, D 6 k 15                   rqa 0.9498  autocorr 0.9807
parzen, D 6 h 0.7                      rqa 0.9545  autocorr 0.9838
parzen, D 6 h 1.0                      rqa 0.9552  autocorr 0.9830
kernel ridge, D 27 h 0.7               rqa 0.9653  autocorr 0.9823
kernel ridge, D 27 h 1.4               rqa 0.9637  autocorr 0.9815
neighbours, D 27 k 5                   rqa 0.9468  autocorr 0.9784
neighbours, D 27 k 15                  rqa 0.9367  autocorr 0.9761
parzen, D 27 h 0.7                     rqa 0.9483  autocorr 0.9730
parzen, D 27 h 1.0                     rqa 0.9552  autocorr 0.9738
kernel ridge on the 27 values h 0.7    rqa 0.9483  autocorr 0.9869
kernel ridge on the 27 values h 1.4    rqa 0.9367  autocorr 0.9792
gauss own .00, values and squares      rqa 0.9552  autocorr 0.9884

```

## run_python the mixture on the values without the limit of 2 sd

```python
"""The mixture on the values without the limit of 2 sd (the maps keep the limit)."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_109")
import method
import movement_lab as ml
import store

EASY = ("spectr", "mix", "tsfresh")
rows = store.stored() + [np.load(store.path(n, 3, f), allow_pickle=True)[0] for n in EASY for f in range(9)]
data = {n: ml.load(n) for n in ("rqa", "autocorr") + EASY}


def end(r, limit, own, D=27, rounds=15):
    X, _, _ = data[r["name"]]
    Z, V = ml.standardize(X[r["tr"]], X[r["te"]])
    Z, V = np.clip(Z, -limit, limit), np.clip(V, -limit, limit)
    lab = np.unique(r["a"], return_inverse=True)[1]
    A = method.units(Z, lab)[0][:, -D:]
    Y, B = Z @ A, V @ A
    P = np.eye(lab.max() + 1)[lab]
    for _ in range(rounds):
        L = method.density(Y, *method.widths(Y, P, own), P, own)
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
    M = method.widths(Y, P, own)
    return method.density(Y, *M, P, own).argmax(1), method.density(B, *M).argmax(1)


print("%-28s %7s %7s %7s | %7s %7s %7s | training rows %7s %7s" % ("", "rqa", "autoc", "mean", *EASY, "rqa", "autoc"))
for D in (27, 6):
    for limit in (2.0, 2.3, 9.0):
        for own in (0.0, 0.1, 0.25, 0.5):
            te, tr = {}, {}
            for r in rows:
                a, b = end(r, limit, own, D)
                te.setdefault(r["name"], []).append(ml.hits(a, b, r["ytr"], r["yte"]).mean())
                tr.setdefault(r["name"], []).append(ml.hits(a, a, r["ytr"], r["ytr"]).mean())
            m = {k: np.mean(v) for k, v in te.items()}
            print("D %2d limit %.1f own %.2f        %.4f  %.4f  %.4f | %.4f  %.4f  %.4f |               %.4f  %.4f" % (
                D, limit, own, m["rqa"], m["autocorr"], (m["rqa"] + m["autocorr"]) / 2, *[m[n] for n in EASY],
                np.mean(tr["rqa"]), np.mean(tr["autocorr"])))

```

```
script: scripts/step09.py
exit code: 0   time: 18.3 s
--- stdout ---
                                 rqa   autoc    mean |  spectr     mix tsfresh | training rows     rqa   autoc
D 27 limit 2.0 own 0.00        0.9375  0.9761  0.9568 | 0.9884  0.9838  0.9884 |               0.9383  0.9737
D 27 limit 2.0 own 0.10        0.9398  0.9792  0.9595 | 0.9931  0.9884  0.9931 |               0.9412  0.9775
D 27 limit 2.0 own 0.25        0.9375  0.9830  0.9603 | 0.9977  0.9931  0.9954 |               0.9387  0.9803
D 27 limit 2.0 own 0.50        0.9298  0.9846  0.9572 | 0.9931  0.9884  0.9977 |               0.9303  0.9816
D 27 limit 2.3 own 0.00        0.9375  0.9792  0.9583 | 0.9907  0.9861  0.9907 |               0.9389  0.9784
D 27 limit 2.3 own 0.10        0.9375  0.9799  0.9587 | 0.9954  0.9907  0.9931 |               0.9385  0.9804
D 27 limit 2.3 own 0.25        0.9390  0.9838  0.9614 | 0.9977  0.9907  0.9954 |               0.9358  0.9820
D 27 limit 2.3 own 0.50        0.9306  0.9830  0.9568 | 0.9931  0.9907  0.9977 |               0.9300  0.9833
D 27 limit 9.0 own 0.00        0.9344  0.9784  0.9564 | 0.9907  0.9884  0.9907 |               0.9352  0.9786
D 27 limit 9.0 own 0.10        0.9367  0.9799  0.9583 | 0.9954  0.9884  0.9931 |               0.9371  0.9802
D 27 limit 9.0 own 0.25        0.9375  0.9838  0.9606 | 0.9977  0.9907  0.9954 |               0.9358  0.9821
D 27 limit 9.0 own 0.50        0.9336  0.9830  0.9583 | 0.9954  0.9884  0.9977 |               0.9332  0.9833
D  6 limit 2.0 own 0.00        0.9352  0.9722  0.9537 | 0.9907  0.9861  0.9907 |               0.9381  0.9787
D  6 limit 2.0 own 0.10        0.9329  0.9761  0.9545 | 0.9907  0.9884  0.9931 |               0.9388  0.9796
D  6 limit 2.0 own 0.25        0.9329  0.9761  0.9545 | 0.9931  0.9884  0.9931 |               0.9386  0.9803
D  6 limit 2.0 own 0.50        0.9352  0.9799  0.9576 | 0.9954  0.9907  0.9931 |               0.9366  0.9807
D  6 limit 2.3 own 0.00        0.9329  0.9753  0.9541 | 0.9907  0.9884  0.9931 |               0.9396  0.9792
D  6 limit 2.3 own 0.10        0.9329  0.9753  0.9541 | 0.9931  0.9884  0.9931 |               0.9399  0.9796
D  6 limit 2.3 own 0.25        0.9336  0.9769  0.9552 | 0.9954  0.9907  0.9931 |               0.9405  0.9806
D  6 limit 2.3 own 0.50        0.9352  0.9799  0.9576 | 0.9954  0.9907  0.9931 |               0.9380  0.9805
D  6 limit 9.0 own 0.00        0.9329  0.9753  0.9541 | 0.9907  0.9884  0.9931 |               0.9389  0.9792
D  6 limit 9.0 own 0.10        0.9329  0.9753  0.9541 | 0.9954  0.9884  0.9931 |               0.9394  0.9799
D  6 limit 9.0 own 0.25        0.9336  0.9769  0.9552 | 0.9954  0.9907  0.9931 |               0.9396  0.9804
D  6 limit 9.0 own 0.50        0.9329  0.9799  0.9564 | 0.9954  0.9907  0.9931 |               0.9388  0.9806

```

## Summary

```
Built: the voted groups are only the start of a Gaussian mixture in all 27 directions. Every group has its own share, mean and scatter (one quarter own, three quarters common scatter, chosen on seeds 3 to 5 where half own was too noisy for 27 directions in rqa), 15 rounds with soft probabilities; a training row is judged without itself (closed formula), new rows go to the group with the largest share times density and need no map any more. Deviation from the idea: all 27 directions instead of 6 to 8 (6 directions with half own scatter gave nearly the same, 0.957 against 0.960). Score: 0.9612 against 0.9523, +0.0090 (standard error 0.0039, children better / worse 20 / 7), rqa +0.012, autocorr +0.006; on seed 3 the three easy sets did not lose (spectr 0.998, mix 0.993, tsfresh 0.995). Reason (tested): most of the gain comes from placing the new rows. Before, new rows were 1.3 points worse than training rows in rqa (0.917 and 0.930), now they are equal (0.938 and 0.939); even a common scatter without any mixture round gives +0.006. The own scatter adds the gain in autocorr. What is still wrong: in rqa 24% of the bench jumps (11% go to shuttle run, 12% to cone shuffle run), 9% of the cone shuffle runs (to ring collection and shuttle run) and 5% of the crawling (to hoops); in autocorr 7% of the hoops (to ring collection). The start is no longer the limit: the mixture started from the true labels ends at 0.941 in rqa, ours at 0.938. With known labels the same rule gets 0.955 in rqa, without the limit of 2 sd 0.963, and kernel ridge regression 0.965, so the room that is left needs a border that is not Gaussian or groups that do not drift away from the tasks. Without labels, taking off the limit in the mixture changed nothing (0.9606 against 0.9603).
```

