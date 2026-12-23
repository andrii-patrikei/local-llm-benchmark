# Squares unmask tasks with the same mean

Only for the mixture at the end (units, mixture and the placing of new rows) every segment gets 54 columns instead of 27: the limited values z and additionally 0.5 * z^2. The maps, the links, the cuts and the merging keep the 27 values. units() then gives 54 directions in units of the scatter inside the groups, and the mixture runs there as now, with the own share of the scatter chosen between 0 and 0.25 because 54 directions leave less room for a scatter of every group.

Why: z^2 says how far a segment lies from the child's mean on either side, so two tasks with equal mean and unequal spread get different means in the new columns, and the border becomes curved in every single feature with only 27 more numbers per group. With known labels a common scatter on values and squares gave 0.988 in autocorr against 0.982 without squares (now 0.985) and 0.955 in rqa against 0.950.

## run_python values and squares in the mixture, own share 0 to 0.25, with and without the limit, seeds 3 to 5

```python
"""Values and squares in the mixture at the end, stored starting groups of seeds 3 to 5 (rqa,
autocorr) and of seed 3 for the easy sets. Also from the true tasks (diagnosis only)."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import glob
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_109")
import method as best
import movement_lab as ml

STORE = "/home/claude/desks/opus/idea_109/store"
EASY = ("spectr", "mix", "tsfresh")
T0 = time.time()
data = {n: ml.load(n)[0] for n in ("rqa", "autocorr") + EASY}


def both(Z, f=0.5):
    return np.hstack([Z, f * Z ** 2])


def mix(Q, R, lab, own, rounds=15):
    """The mixture of the current best with another own share. Groups of training and new rows."""
    lab = np.unique(lab, return_inverse=True)[1]
    A = best.units(Q, lab)[0]
    Y, B = Q @ A, R @ A
    P = np.eye(lab.max() + 1)[lab]
    for _ in range(rounds):
        L = best.density(Y, *best.widths(Y, P, own), P, own)
        P = np.exp(L - L.max(1, keepdims=True))
        P = P[:, P.sum(0) > 1]
        P /= P.sum(1, keepdims=True)
    M = best.widths(Y, P, own)
    return best.density(Y, *M, P, own).argmax(1), best.density(B, *M, None, own).argmax(1)


def work(file):
    if time.time() - T0 > 100:
        return None
    r = np.load(file, allow_pickle=True)[0]
    X, y, t, out = data[r["name"]], r["ytr"], r["yte"], {}
    Z0, V0 = ml.standardize(X[r["tr"]], X[r["te"]])

    def put(k, ab):
        a, b = ab
        out[k] = ml.hits(a, b, y, t).mean(), ml.hits(a, a, y, y).mean()
    for start, lab in (("ours ", r["a"]), ("truth", y - 1)):
        for limit in (2.0, 9.0):
            Z, V = np.clip(Z0, -limit, limit), np.clip(V0, -limit, limit)
            put("%s limit %.0f  27 values, own .25" % (start, limit), mix(Z, V, lab, 0.25))
            for own in (0.0, 0.1, 0.25):
                put("%s limit %.0f  with squares, own %.2f" % (start, limit, own), mix(both(Z), both(V), lab, own))
    return r["name"], out


if __name__ == "__main__":
    files = sorted(glob.glob(STORE + "/*.npy"), key=lambda f: (os.path.basename(f).split("_")[1:], f))
    files = [f for f in files if int(os.path.basename(f).split("_")[1]) <= 5]
    with ProcessPoolExecutor(2) as pool:
        got = [g for g in pool.map(work, files, chunksize=1) if g]
    sets = ("rqa", "autocorr") + EASY
    print("%.0f s, folds %s" % (time.time() - T0, {s: sum(g[0] == s for g in got) for s in sets}))
    print("%-38s %7s %7s %7s | %7s %7s %7s | training rows %7s %7s" % ("", "rqa", "autoc", "mean", *EASY, "rqa", "autoc"))
    for k in got[0][1]:
        te = [np.mean([g[1][k][0] for g in got if g[0] == s] or [np.nan]) for s in sets]
        tr = [np.mean([g[1][k][1] for g in got if g[0] == s] or [np.nan]) for s in sets]
        print("%-38s %.4f  %.4f  %.4f | %.4f  %.4f  %.4f |               %.4f  %.4f" % (k, te[0], te[1], np.mean(te[:2]), *te[2:], tr[0], tr[1]))

```

```
script: scripts/step01.py
exit code: 0   time: 22.96 s
--- stdout ---
23 s, folds {'rqa': 27, 'autocorr': 27, 'spectr': 9, 'mix': 9, 'tsfresh': 9}
                                           rqa   autoc    mean |  spectr     mix tsfresh | training rows     rqa   autoc
ours  limit 2  27 values, own .25      0.9375  0.9830  0.9603 | 0.9977  0.9931  0.9954 |               0.9387  0.9803
ours  limit 2  with squares, own 0.00  0.9082  0.9769  0.9425 | 0.9907  0.9884  0.9907 |               0.9030  0.9657
ours  limit 2  with squares, own 0.10  0.9182  0.9853  0.9518 | 0.9977  0.9907  0.9931 |               0.9247  0.9797
ours  limit 2  with squares, own 0.25  0.9213  0.9838  0.9525 | 0.9954  0.9907  0.9931 |               0.9293  0.9824
ours  limit 9  27 values, own .25      0.9375  0.9838  0.9606 | 0.9977  0.9907  0.9954 |               0.9358  0.9821
ours  limit 9  with squares, own 0.00  0.9128  0.9761  0.9444 | 0.9954  0.9884  0.9907 |               0.9064  0.9626
ours  limit 9  with squares, own 0.10  0.9321  0.9807  0.9564 | 0.9977  0.9884  0.9907 |               0.9269  0.9742
ours  limit 9  with squares, own 0.25  0.9344  0.9830  0.9587 | 0.9977  0.9954  0.9954 |               0.9380  0.9814
truth limit 2  27 values, own .25      0.9414  0.9830  0.9622 | 0.9977  0.9954  0.9954 |               0.9432  0.9810
truth limit 2  with squares, own 0.00  0.9097  0.9784  0.9441 | 0.9907  0.9884  0.9907 |               0.9059  0.9700
truth limit 2  with squares, own 0.10  0.9252  0.9869  0.9560 | 0.9977  0.9907  0.9931 |               0.9357  0.9815
truth limit 2  with squares, own 0.25  0.9329  0.9846  0.9587 | 0.9954  0.9931  0.9931 |               0.9389  0.9856
truth limit 9  27 values, own .25      0.9429  0.9838  0.9633 | 0.9977  0.9931  0.9954 |               0.9399  0.9838
truth limit 9  with squares, own 0.00  0.9159  0.9730  0.9444 | 0.9954  0.9884  0.9907 |               0.9096  0.9687
truth limit 9  with squares, own 0.10  0.9360  0.9807  0.9583 | 0.9977  0.9884  0.9907 |               0.9361  0.9794
truth limit 9  with squares, own 0.25  0.9398  0.9838  0.9618 | 0.9977  0.9954  0.9954 |               0.9442  0.9860

```

## run_python squares only at the end: the present mixture gives the groups, values and squares place the rows (0, 1, 3 more rounds)

```python
"""Values and squares in the mixture at the end, stored starting groups of seeds 3 to 5 (rqa,
autocorr) and of seed 3 for the easy sets. Also from the true tasks (diagnosis only)."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import glob
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_109")
import method as best
import movement_lab as ml

STORE = "/home/claude/desks/opus/idea_109/store"
EASY = ("spectr", "mix", "tsfresh")
T0 = time.time()
data = {n: ml.load(n)[0] for n in ("rqa", "autocorr") + EASY}


def both(Z, f=0.5):
    return np.hstack([Z, f * Z ** 2])


def mix(Q, R, lab, own, rounds=15):
    """The mixture of the current best with another own share. Groups of training and new rows."""
    lab = np.unique(lab, return_inverse=True)[1]
    A = best.units(Q, lab)[0]
    Y, B = Q @ A, R @ A
    P = np.eye(lab.max() + 1)[lab]
    for _ in range(rounds):
        L = best.density(Y, *best.widths(Y, P, own), P, own)
        P = np.exp(L - L.max(1, keepdims=True))
        P = P[:, P.sum(0) > 1]
        P /= P.sum(1, keepdims=True)
    M = best.widths(Y, P, own)
    return best.density(Y, *M, P, own).argmax(1), best.density(B, *M, None, own).argmax(1)


def memberships(Q, lab, own=0.25, rounds=15):
    """Probabilities of the training rows after the present mixture."""
    lab = np.unique(lab, return_inverse=True)[1]
    Y = Q @ best.units(Q, lab)[0]
    P = np.eye(lab.max() + 1)[lab]
    for _ in range(rounds + 1):
        L = best.density(Y, *best.widths(Y, P, own), P, own)
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
    return P


def go_on(Q, R, P, own, rounds):
    """The mixture goes on from the probabilities P with other columns Q. New rows R."""
    A = best.units(Q, np.unique(P.argmax(1), return_inverse=True)[1])[0]
    Y, B = Q @ A, R @ A
    for _ in range(rounds):
        L = best.density(Y, *best.widths(Y, P, own), P, own)
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
    M = best.widths(Y, P, own)
    return P.argmax(1), best.density(B, *M, None, own).argmax(1)


def work(file):
    if time.time() - T0 > 100:
        return None
    r = np.load(file, allow_pickle=True)[0]
    X, y, t, out = data[r["name"]], r["ytr"], r["yte"], {}
    Z0, V0 = ml.standardize(X[r["tr"]], X[r["te"]])

    def put(k, ab):
        a, b = ab
        out[k] = ml.hits(a, b, y, t).mean(), ml.hits(a, a, y, y).mean()
    Z, V = np.clip(Z0, -2, 2), np.clip(V0, -2, 2)
    put("now", mix(Z, V, r["a"], 0.25))
    P = memberships(Z, r["a"])
    for limit in (2.0, 9.0):
        Z, V = np.clip(Z0, -limit, limit), np.clip(V0, -limit, limit)
        put("limit %.0f rounds 0, 27 values, own .25" % limit, go_on(Z, V, P, 0.25, 0))
        for rounds in (0, 1, 3):
            for own in (0.0, 0.1, 0.25):
                put("limit %.0f rounds %d, squares, own %.2f" % (limit, rounds, own), go_on(both(Z), both(V), P, own, rounds))
        A = best.units(Z, P.argmax(1))[0]
        Y, B = Z @ A, V @ A
        for own in (0.0, 0.1, 0.25):                                   # squares only of the six directions that separate best
            put("limit %.0f rounds 0, 6 squares, own %.2f" % (limit, own),
                go_on(np.hstack([Y, 0.5 * Y[:, -6:] ** 2]), np.hstack([B, 0.5 * B[:, -6:] ** 2]), P, own, 0))
    return r["name"], out


if __name__ == "__main__":
    files = sorted(glob.glob(STORE + "/*.npy"), key=lambda f: (os.path.basename(f).split("_")[1:], f))
    files = [f for f in files if int(os.path.basename(f).split("_")[1]) <= 5]
    with ProcessPoolExecutor(2) as pool:
        got = [g for g in pool.map(work, files, chunksize=1) if g]
    sets = ("rqa", "autocorr") + EASY
    print("%.0f s, folds %s" % (time.time() - T0, {s: sum(g[0] == s for g in got) for s in sets}))
    print("%-38s %7s %7s %7s | %7s %7s %7s | training rows %7s %7s" % ("", "rqa", "autoc", "mean", *EASY, "rqa", "autoc"))
    for k in got[0][1]:
        te = [np.mean([g[1][k][0] for g in got if g[0] == s] or [np.nan]) for s in sets]
        tr = [np.mean([g[1][k][1] for g in got if g[0] == s] or [np.nan]) for s in sets]
        print("%-38s %.4f  %.4f  %.4f | %.4f  %.4f  %.4f |               %.4f  %.4f" % (k, te[0], te[1], np.mean(te[:2]), *te[2:], tr[0], tr[1]))

```

```
script: scripts/step02.py
exit code: 0   time: 9.92 s
--- stdout ---
10 s, folds {'rqa': 27, 'autocorr': 27, 'spectr': 9, 'mix': 9, 'tsfresh': 9}
                                           rqa   autoc    mean |  spectr     mix tsfresh | training rows     rqa   autoc
now                                    0.9375  0.9830  0.9603 | 0.9977  0.9931  0.9954 |               0.9387  0.9803
limit 2 rounds 0, 27 values, own .25   0.9375  0.9823  0.9599 | 0.9977  0.9931  0.9954 |               0.9387  0.9803
limit 2 rounds 0, squares, own 0.00    0.9367  0.9884  0.9626 | 0.9931  0.9884  0.9954 |               0.9387  0.9803
limit 2 rounds 0, squares, own 0.10    0.9336  0.9869  0.9603 | 0.9977  0.9884  0.9954 |               0.9387  0.9803
limit 2 rounds 0, squares, own 0.25    0.9244  0.9861  0.9552 | 0.9977  0.9931  0.9977 |               0.9387  0.9803
limit 2 rounds 1, squares, own 0.00    0.9259  0.9838  0.9549 | 0.9931  0.9884  0.9907 |               0.9189  0.9742
limit 2 rounds 1, squares, own 0.10    0.9336  0.9853  0.9595 | 0.9977  0.9884  0.9931 |               0.9264  0.9800
limit 2 rounds 1, squares, own 0.25    0.9336  0.9823  0.9579 | 0.9954  0.9907  0.9954 |               0.9265  0.9799
limit 2 rounds 3, squares, own 0.00    0.9159  0.9815  0.9487 | 0.9931  0.9884  0.9907 |               0.9152  0.9728
limit 2 rounds 3, squares, own 0.10    0.9282  0.9861  0.9572 | 0.9977  0.9907  0.9931 |               0.9253  0.9799
limit 2 rounds 3, squares, own 0.25    0.9306  0.9838  0.9572 | 0.9954  0.9907  0.9931 |               0.9262  0.9809
limit 2 rounds 0, 6 squares, own 0.00  0.9252  0.9784  0.9518 | 0.9907  0.9838  0.9907 |               0.9387  0.9803
limit 2 rounds 0, 6 squares, own 0.10  0.9290  0.9799  0.9545 | 0.9954  0.9861  0.9931 |               0.9387  0.9803
limit 2 rounds 0, 6 squares, own 0.25  0.9275  0.9846  0.9560 | 0.9954  0.9884  0.9954 |               0.9387  0.9803
limit 9 rounds 0, 27 values, own .25   0.9367  0.9830  0.9599 | 0.9977  0.9907  0.9954 |               0.9387  0.9803
limit 9 rounds 0, squares, own 0.00    0.9414  0.9861  0.9637 | 0.9954  0.9907  0.9931 |               0.9387  0.9803
limit 9 rounds 0, squares, own 0.10    0.9414  0.9830  0.9622 | 0.9977  0.9884  0.9954 |               0.9387  0.9803
limit 9 rounds 0, squares, own 0.25    0.9360  0.9807  0.9583 | 1.0000  0.9954  0.9977 |               0.9387  0.9803
limit 9 rounds 1, squares, own 0.00    0.9329  0.9807  0.9568 | 0.9954  0.9884  0.9907 |               0.9290  0.9715
limit 9 rounds 1, squares, own 0.10    0.9375  0.9807  0.9591 | 0.9977  0.9884  0.9907 |               0.9327  0.9745
limit 9 rounds 1, squares, own 0.25    0.9390  0.9807  0.9599 | 0.9977  0.9931  0.9954 |               0.9320  0.9796
limit 9 rounds 3, squares, own 0.00    0.9252  0.9784  0.9518 | 0.9954  0.9884  0.9907 |               0.9214  0.9713
limit 9 rounds 3, squares, own 0.10    0.9329  0.9799  0.9564 | 0.9977  0.9884  0.9907 |               0.9312  0.9756
limit 9 rounds 3, squares, own 0.25    0.9383  0.9815  0.9599 | 0.9977  0.9954  0.9954 |               0.9332  0.9798
limit 9 rounds 0, 6 squares, own 0.00  0.9306  0.9761  0.9533 | 0.9931  0.9861  0.9884 |               0.9387  0.9803
limit 9 rounds 0, 6 squares, own 0.10  0.9329  0.9792  0.9560 | 0.9954  0.9884  0.9931 |               0.9387  0.9803
limit 9 rounds 0, 6 squares, own 0.25  0.9321  0.9830  0.9576 | 0.9977  0.9931  0.9977 |               0.9387  0.9803

```

## run_python more stored starts (seeds 6 to 8), squares in the placing step alone and together with the present rule

```python
"""Values and squares in the mixture at the end, stored starting groups of seeds 3 to 5 (rqa,
autocorr) and of seed 3 for the easy sets. Also from the true tasks (diagnosis only)."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import glob
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_109")
import method as best
import movement_lab as ml

OLD = "/home/claude/desks/opus/idea_109/store"
STORE = "/home/claude/desks/opus/idea_112/store"
LIMIT = 84
EASY = ("spectr", "mix", "tsfresh")
T0 = time.time()
data = {n: ml.load(n)[0] for n in ("rqa", "autocorr") + EASY}


def both(Z, f=0.5):
    return np.hstack([Z, f * Z ** 2])


def mix(Q, R, lab, own, rounds=15):
    """The mixture of the current best with another own share. Groups of training and new rows."""
    lab = np.unique(lab, return_inverse=True)[1]
    A = best.units(Q, lab)[0]
    Y, B = Q @ A, R @ A
    P = np.eye(lab.max() + 1)[lab]
    for _ in range(rounds):
        L = best.density(Y, *best.widths(Y, P, own), P, own)
        P = np.exp(L - L.max(1, keepdims=True))
        P = P[:, P.sum(0) > 1]
        P /= P.sum(1, keepdims=True)
    M = best.widths(Y, P, own)
    return best.density(Y, *M, P, own).argmax(1), best.density(B, *M, None, own).argmax(1)


def memberships(Q, lab, own=0.25, rounds=15):
    """Probabilities of the training rows after the present mixture."""
    lab = np.unique(lab, return_inverse=True)[1]
    Y = Q @ best.units(Q, lab)[0]
    P = np.eye(lab.max() + 1)[lab]
    for _ in range(rounds + 1):
        L = best.density(Y, *best.widths(Y, P, own), P, own)
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
    return P


def go_on(Q, R, P, own, rounds):
    """The mixture goes on from the probabilities P with other columns Q. New rows R."""
    A = best.units(Q, np.unique(P.argmax(1), return_inverse=True)[1])[0]
    Y, B = Q @ A, R @ A
    for _ in range(rounds):
        L = best.density(Y, *best.widths(Y, P, own), P, own)
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
    M = best.widths(Y, P, own)
    return P.argmax(1), best.density(B, *M, None, own).argmax(1)


def make(job):
    """Stores the voted groups (before the mixture) of one fold."""
    name, seed, f = job
    file = "%s/%s_%d_%d.npy" % (STORE, name, seed, f)
    if os.path.exists(file) or time.time() - T0 > LIMIT:
        return 0
    X, y, child = ml.load(name)
    te = np.asarray(ml.folds(child, seed)[f])
    tr = np.setdiff1d(np.arange(len(X)), te)
    Z = np.clip(ml.standardize(X[tr], X[te])[0], -2, 2)
    S, Y = best.second_round(Z, seed)
    lab = best.agree(best.many_cuts(best.space(S), Y, seed))
    np.save(file, np.array([dict(name=name, seed=seed, fold=f, tr=tr, te=te, ytr=y[tr], yte=y[te], a=lab)], dtype=object), allow_pickle=True)
    return 1


def prob(L):
    P = np.exp(L - L.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def rule(Q, R, P, own):
    """Log densities of the new rows R when the training rows Q have the probabilities P."""
    A = best.units(Q, np.unique(P.argmax(1), return_inverse=True)[1])[0]
    L = best.density(R @ A, *best.widths(Q @ A, P, own), None, own)
    return L - np.logaddexp.reduce(L, axis=1)[:, None]


def work(file):
    r = np.load(file, allow_pickle=True)[0]
    X, y, t, out = data[r["name"]], r["ytr"], r["yte"], {}
    Z0, V0 = ml.standardize(X[r["tr"]], X[r["te"]])
    Z, V = np.clip(Z0, -2, 2), np.clip(V0, -2, 2)
    P = memberships(Z, r["a"])
    g = P.argmax(1)

    def put(k, L):
        out[k] = ml.hits(g, L.argmax(1), y, t).mean()
    now = rule(Z, V, P, 0.25)
    put("now (27 values, limit 2, own .25)", now)
    put("27 values, no limit, own .25", rule(Z0, V0, P, 0.25))
    for limit, A, B in ((2, Z, V), (9, Z0, V0)):
        for own in (0.0, 0.05, 0.1, 0.25):
            L = rule(both(A), both(B), P, own)
            put("squares, limit %d, own %.2f" % (limit, own), L)
            if own in (0.0, 0.1):
                put("squares, limit %d, own %.2f + now, logs" % (limit, own), L + now)
                put("squares, limit %d, own %.2f + now, probabilities" % (limit, own), np.exp(L) + np.exp(now))
    return r["name"], r["seed"], out


if __name__ == "__main__":
    sets = ("rqa", "autocorr") + EASY
    jobs = [(n, s, f) for s in (6, 7, 8) for f in range(9) for n in ("rqa", "autocorr")]
    jobs += [(n, s, f) for s in (4, 5) for f in range(9) for n in EASY]
    with ProcessPoolExecutor(2) as pool:
        made = sum(pool.map(make, jobs, chunksize=1))
        t1 = time.time() - T0
        files = sorted(glob.glob(OLD + "/*.npy") + glob.glob(STORE + "/*.npy"))
        seen = {}
        for f in files:
            seen[os.path.basename(f)] = f
        got = list(pool.map(work, seen.values(), chunksize=2))
    print("new starts %d in %.0f s, all %.0f s, folds %s" % (made, t1, time.time() - T0, {s: sum(g[0] == s for g in got) for s in sets}))
    print("%-48s %7s %7s %7s | %7s %7s %7s | %7s" % ("", "rqa", "autoc", "mean", *EASY, "five"))
    for k in got[0][2]:
        te = [np.mean([g[2][k] for g in got if g[0] == s] or [np.nan]) for s in sets]
        print("%-48s %.4f  %.4f  %.4f | %.4f  %.4f  %.4f | %.4f" % (k, te[0], te[1], np.mean(te[:2]), *te[2:], np.mean(te)))

```

```
script: scripts/step03.py
exit code: 0   time: 90.69 s
--- stdout ---
new starts 54 in 86 s, all 91 s, folds {'rqa': 54, 'autocorr': 54, 'spectr': 9, 'mix': 9, 'tsfresh': 9}
                                                     rqa   autoc    mean |  spectr     mix tsfresh |    five
now (27 values, limit 2, own .25)                0.9363  0.9819  0.9591 | 0.9977  0.9931  0.9954 | 0.9809
27 values, no limit, own .25                     0.9360  0.9823  0.9591 | 0.9977  0.9907  0.9954 | 0.9804
squares, limit 2, own 0.00                       0.9325  0.9880  0.9603 | 0.9931  0.9884  0.9954 | 0.9795
squares, limit 2, own 0.00 + now, logs           0.9363  0.9869  0.9616 | 0.9977  0.9884  0.9977 | 0.9814
squares, limit 2, own 0.00 + now, probabilities  0.9352  0.9877  0.9614 | 0.9977  0.9907  0.9977 | 0.9818
squares, limit 2, own 0.05                       0.9313  0.9896  0.9605 | 0.9954  0.9884  0.9954 | 0.9800
squares, limit 2, own 0.10                       0.9306  0.9884  0.9595 | 0.9977  0.9884  0.9954 | 0.9801
squares, limit 2, own 0.10 + now, logs           0.9352  0.9861  0.9606 | 0.9977  0.9907  1.0000 | 0.9819
squares, limit 2, own 0.10 + now, probabilities  0.9352  0.9865  0.9608 | 0.9977  0.9931  1.0000 | 0.9825
squares, limit 2, own 0.25                       0.9271  0.9877  0.9574 | 0.9977  0.9931  0.9977 | 0.9806
squares, limit 9, own 0.00                       0.9363  0.9869  0.9616 | 0.9954  0.9907  0.9931 | 0.9805
squares, limit 9, own 0.00 + now, logs           0.9387  0.9853  0.9620 | 0.9977  0.9907  0.9931 | 0.9811
squares, limit 9, own 0.00 + now, probabilities  0.9375  0.9853  0.9614 | 0.9977  0.9907  0.9931 | 0.9809
squares, limit 9, own 0.05                       0.9379  0.9846  0.9612 | 0.9954  0.9884  0.9954 | 0.9803
squares, limit 9, own 0.10                       0.9390  0.9838  0.9614 | 0.9977  0.9884  0.9954 | 0.9809
squares, limit 9, own 0.10 + now, logs           0.9375  0.9846  0.9610 | 0.9977  0.9931  0.9977 | 0.9821
squares, limit 9, own 0.10 + now, probabilities  0.9363  0.9846  0.9605 | 0.9977  0.9931  0.9977 | 0.9819
squares, limit 9, own 0.25                       0.9344  0.9803  0.9574 | 1.0000  0.9954  0.9977 | 0.9816

```

## run_python more folds of the easy sets, squares or sizes together with the present rule, difference by child

```python
"""Values and squares in the mixture at the end, stored starting groups of seeds 3 to 5 (rqa,
autocorr) and of seed 3 for the easy sets. Also from the true tasks (diagnosis only)."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import glob
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_109")
import method as best
import movement_lab as ml

OLD = "/home/claude/desks/opus/idea_109/store"
STORE = "/home/claude/desks/opus/idea_112/store"
LIMIT = 84
EASY = ("spectr", "mix", "tsfresh")
T0 = time.time()
data = {n: ml.load(n)[0] for n in ("rqa", "autocorr") + EASY}


def both(Z, f=0.5):
    return np.hstack([Z, f * Z ** 2])


def mix(Q, R, lab, own, rounds=15):
    """The mixture of the current best with another own share. Groups of training and new rows."""
    lab = np.unique(lab, return_inverse=True)[1]
    A = best.units(Q, lab)[0]
    Y, B = Q @ A, R @ A
    P = np.eye(lab.max() + 1)[lab]
    for _ in range(rounds):
        L = best.density(Y, *best.widths(Y, P, own), P, own)
        P = np.exp(L - L.max(1, keepdims=True))
        P = P[:, P.sum(0) > 1]
        P /= P.sum(1, keepdims=True)
    M = best.widths(Y, P, own)
    return best.density(Y, *M, P, own).argmax(1), best.density(B, *M, None, own).argmax(1)


def memberships(Q, lab, own=0.25, rounds=15):
    """Probabilities of the training rows after the present mixture."""
    lab = np.unique(lab, return_inverse=True)[1]
    Y = Q @ best.units(Q, lab)[0]
    P = np.eye(lab.max() + 1)[lab]
    for _ in range(rounds + 1):
        L = best.density(Y, *best.widths(Y, P, own), P, own)
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
    return P


def go_on(Q, R, P, own, rounds):
    """The mixture goes on from the probabilities P with other columns Q. New rows R."""
    A = best.units(Q, np.unique(P.argmax(1), return_inverse=True)[1])[0]
    Y, B = Q @ A, R @ A
    for _ in range(rounds):
        L = best.density(Y, *best.widths(Y, P, own), P, own)
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
    M = best.widths(Y, P, own)
    return P.argmax(1), best.density(B, *M, None, own).argmax(1)


def make(job):
    """Stores the voted groups (before the mixture) of one fold."""
    name, seed, f = job
    file = "%s/%s_%d_%d.npy" % (STORE, name, seed, f)
    if os.path.exists(file) or time.time() - T0 > LIMIT:
        return 0
    X, y, child = ml.load(name)
    te = np.asarray(ml.folds(child, seed)[f])
    tr = np.setdiff1d(np.arange(len(X)), te)
    Z = np.clip(ml.standardize(X[tr], X[te])[0], -2, 2)
    S, Y = best.second_round(Z, seed)
    lab = best.agree(best.many_cuts(best.space(S), Y, seed))
    np.save(file, np.array([dict(name=name, seed=seed, fold=f, tr=tr, te=te, ytr=y[tr], yte=y[te], a=lab)], dtype=object), allow_pickle=True)
    return 1


def prob(L):
    P = np.exp(L - L.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def rule(Q, R, P, own):
    """Log densities of the new rows R when the training rows Q have the probabilities P."""
    A = best.units(Q, np.unique(P.argmax(1), return_inverse=True)[1])[0]
    L = best.density(R @ A, *best.widths(Q @ A, P, own), None, own)
    return L - np.logaddexp.reduce(L, axis=1)[:, None]


def work(file):
    r = np.load(file, allow_pickle=True)[0]
    X, y, t, out = data[r["name"]], r["ytr"], r["yte"], {}
    Z0, V0 = ml.standardize(X[r["tr"]], X[r["te"]])
    Z, V = np.clip(Z0, -2, 2), np.clip(V0, -2, 2)
    P = memberships(Z, r["a"])
    g = P.argmax(1)

    def put(k, L):
        out[k] = ml.hits(g, L.argmax(1), y, t).mean()
    def put(k, L):
        out[k] = ml.hits(g, L.argmax(1), y, t)
    size = lambda A: np.hstack([A, np.abs(A)])
    now = rule(Z, V, P, 0.25)
    free = rule(Z0, V0, P, 0.25)
    q2, q9 = rule(both(Z), both(V), P, 0.1), rule(both(Z0), both(V0), P, 0.1)
    s2, s9 = rule(size(Z), size(V), P, 0.1), rule(size(Z0), size(V0), P, 0.1)
    put("now (27 values, limit 2, own .25)", now)
    put("squares limit 2", q2)
    put("squares no limit", q9)
    put("sizes |z| limit 2", s2)
    put("sizes |z| no limit", s9)
    put("now + squares limit 2", now + q2)
    put("now + squares no limit", now + q9)
    put("now + sizes limit 2", now + s2)
    put("now + sizes no limit", now + s9)
    put("now + both squares", now + q2 + q9)
    put("now + free + both squares", now + free + q2 + q9)
    put("2 now + both squares", 2 * now + q2 + q9)
    out["rows"] = r["te"]
    return r["name"], r["seed"], out


if __name__ == "__main__":
    sets = ("rqa", "autocorr") + EASY
    jobs = [(n, s, f) for s in (6, 7, 8) for f in range(9) for n in ("rqa", "autocorr")]
    jobs += [(n, s, f) for s in (4, 5) for f in range(9) for n in EASY]
    with ProcessPoolExecutor(2) as pool:
        made = sum(pool.map(make, jobs, chunksize=1))
        t1 = time.time() - T0
        files = sorted(glob.glob(OLD + "/*.npy") + glob.glob(STORE + "/*.npy"))
        seen = {}
        for f in files:
            seen[os.path.basename(f)] = f
        got = list(pool.map(work, seen.values(), chunksize=2))
    print("new starts %d in %.0f s, all %.0f s, folds %s" % (made, t1, time.time() - T0, {s: sum(g[0] == s for g in got) for s in sets}))
    child = ml.load("rqa")[2]
    names = {c: i for i, c in enumerate(dict.fromkeys(child))}
    who = np.array([names[c] for c in child])
    print("%-36s %7s %7s %7s | %7s %7s %7s | %7s | difference by child: two sets, five sets" % ("", "rqa", "autoc", "mean", *EASY, "five"))
    table = {}
    for k in got[0][2]:
        if k == "rows":
            continue
        M = np.zeros((5, len(names)))
        for i, s in enumerate(sets):
            hit, n = np.zeros(len(names)), np.zeros(len(names))
            for g in got:
                if g[0] == s:
                    np.add.at(hit, who[g[2]["rows"]], g[2][k])
                    np.add.at(n, who[g[2]["rows"]], 1)
            M[i] = hit / n
        table[k] = M
        d2, d5 = (M - table["now (27 values, limit 2, own .25)"])[:2].mean(0), (M - table["now (27 values, limit 2, own .25)"]).mean(0)
        se = lambda d: d.std(ddof=1) / np.sqrt(len(d))
        print("%-36s %.4f  %.4f  %.4f | %.4f  %.4f  %.4f | %.4f | %+.4f (%.4f)  %+.4f (%.4f)" % (
            k, *M[:2].mean(1), M[:2].mean(), *M[2:].mean(1), M.mean(), d2.mean(), se(d2), d5.mean(), se(d5)))

```

```
script: scripts/step04.py
exit code: 0   time: 90.23 s
--- stdout ---
new starts 52 in 85 s, all 90 s, folds {'rqa': 54, 'autocorr': 54, 'spectr': 27, 'mix': 26, 'tsfresh': 26}
                                         rqa   autoc    mean |  spectr     mix tsfresh |    five | difference by child: two sets, five sets
now (27 values, limit 2, own .25)    0.9363  0.9819  0.9591 | 0.9961  0.9927  0.9961 | 0.9806 | +0.0000 (0.0000)  +0.0000 (0.0000)
squares limit 2                      0.9306  0.9884  0.9595 | 0.9961  0.9904  0.9946 | 0.9800 | +0.0004 (0.0033)  -0.0006 (0.0022)
squares no limit                     0.9390  0.9838  0.9614 | 0.9969  0.9915  0.9946 | 0.9812 | +0.0023 (0.0028)  +0.0005 (0.0018)
sizes |z| limit 2                    0.9352  0.9819  0.9585 | 0.9954  0.9911  0.9969 | 0.9801 | -0.0006 (0.0026)  -0.0005 (0.0015)
sizes |z| no limit                   0.9371  0.9815  0.9593 | 0.9969  0.9934  0.9969 | 0.9812 | +0.0002 (0.0026)  +0.0005 (0.0013)
now + squares limit 2                0.9352  0.9861  0.9606 | 0.9969  0.9923  0.9977 | 0.9816 | +0.0015 (0.0020)  +0.0010 (0.0011)
now + squares no limit               0.9375  0.9846  0.9610 | 0.9977  0.9942  0.9961 | 0.9820 | +0.0019 (0.0019)  +0.0014 (0.0012)
now + sizes limit 2                  0.9367  0.9830  0.9599 | 0.9946  0.9911  0.9969 | 0.9805 | +0.0008 (0.0019)  -0.0002 (0.0013)
now + sizes no limit                 0.9360  0.9842  0.9601 | 0.9969  0.9942  0.9969 | 0.9816 | +0.0010 (0.0018)  +0.0010 (0.0010)
now + both squares                   0.9367  0.9853  0.9610 | 0.9977  0.9915  0.9958 | 0.9814 | +0.0019 (0.0022)  +0.0008 (0.0016)
now + free + both squares            0.9360  0.9853  0.9606 | 0.9977  0.9942  0.9969 | 0.9820 | +0.0015 (0.0020)  +0.0014 (0.0011)
2 now + both squares                 0.9352  0.9857  0.9605 | 0.9977  0.9942  0.9969 | 0.9819 | +0.0014 (0.0020)  +0.0013 (0.0012)

```

## run_python a ridge for the 54 columns, and both rules naming the training rows together

```python
"""Values and squares in the mixture at the end, stored starting groups of seeds 3 to 5 (rqa,
autocorr) and of seed 3 for the easy sets. Also from the true tasks (diagnosis only)."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import glob
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_109")
import method as best
import movement_lab as ml

OLD = "/home/claude/desks/opus/idea_109/store"
STORE = "/home/claude/desks/opus/idea_112/store"
LIMIT = 0
EASY = ("spectr", "mix", "tsfresh")
T0 = time.time()
data = {n: ml.load(n)[0] for n in ("rqa", "autocorr") + EASY}


def both(Z, f=0.5):
    return np.hstack([Z, f * Z ** 2])


def mix(Q, R, lab, own, rounds=15):
    """The mixture of the current best with another own share. Groups of training and new rows."""
    lab = np.unique(lab, return_inverse=True)[1]
    A = best.units(Q, lab)[0]
    Y, B = Q @ A, R @ A
    P = np.eye(lab.max() + 1)[lab]
    for _ in range(rounds):
        L = best.density(Y, *best.widths(Y, P, own), P, own)
        P = np.exp(L - L.max(1, keepdims=True))
        P = P[:, P.sum(0) > 1]
        P /= P.sum(1, keepdims=True)
    M = best.widths(Y, P, own)
    return best.density(Y, *M, P, own).argmax(1), best.density(B, *M, None, own).argmax(1)


def memberships(Q, lab, own=0.25, rounds=15):
    """Probabilities of the training rows after the present mixture."""
    lab = np.unique(lab, return_inverse=True)[1]
    Y = Q @ best.units(Q, lab)[0]
    P = np.eye(lab.max() + 1)[lab]
    for _ in range(rounds + 1):
        L = best.density(Y, *best.widths(Y, P, own), P, own)
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
    return P


def go_on(Q, R, P, own, rounds):
    """The mixture goes on from the probabilities P with other columns Q. New rows R."""
    A = best.units(Q, np.unique(P.argmax(1), return_inverse=True)[1])[0]
    Y, B = Q @ A, R @ A
    for _ in range(rounds):
        L = best.density(Y, *best.widths(Y, P, own), P, own)
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
    M = best.widths(Y, P, own)
    return P.argmax(1), best.density(B, *M, None, own).argmax(1)


def make(job):
    """Stores the voted groups (before the mixture) of one fold."""
    name, seed, f = job
    file = "%s/%s_%d_%d.npy" % (STORE, name, seed, f)
    if os.path.exists(file) or time.time() - T0 > LIMIT:
        return 0
    X, y, child = ml.load(name)
    te = np.asarray(ml.folds(child, seed)[f])
    tr = np.setdiff1d(np.arange(len(X)), te)
    Z = np.clip(ml.standardize(X[tr], X[te])[0], -2, 2)
    S, Y = best.second_round(Z, seed)
    lab = best.agree(best.many_cuts(best.space(S), Y, seed))
    np.save(file, np.array([dict(name=name, seed=seed, fold=f, tr=tr, te=te, ytr=y[tr], yte=y[te], a=lab)], dtype=object), allow_pickle=True)
    return 1


def prob(L):
    P = np.exp(L - L.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def rule(Q, R, P, own):
    """Log densities of the new rows R when the training rows Q have the probabilities P."""
    A = best.units(Q, np.unique(P.argmax(1), return_inverse=True)[1])[0]
    L = best.density(R @ A, *best.widths(Q @ A, P, own), None, own)
    return L - np.logaddexp.reduce(L, axis=1)[:, None]


def ridged(Q, R, P, own, ridge):
    """The same rule, the common scatter gets a share of its mean variance on the diagonal."""
    n, m, C = best.widths(Q, P, own)
    C = C + ridge * np.trace(C.mean(0)) / Q.shape[1] * np.eye(Q.shape[1])
    L = best.density(R, n, m, C, None, own)
    return L - np.logaddexp.reduce(L, axis=1)[:, None]


def pair(Z, V, Q, R, P, rounds):
    """The two rules name the training rows together (mean of the logs) and learn from this."""
    lab = np.unique(P.argmax(1), return_inverse=True)[1]
    A, B = best.units(Z, lab)[0], best.units(Q, lab)[0]
    Y, X = Z @ A, Q @ B
    for _ in range(rounds):
        L = best.density(Y, *best.widths(Y, P, 0.25), P, 0.25) + best.density(X, *best.widths(X, P, 0.1), P, 0.1)
        P = np.exp((L - L.max(1, keepdims=True)) / 2)
        P /= P.sum(1, keepdims=True)
    L = best.density(V @ A, *best.widths(Y, P, 0.25), None, 0.25) + best.density(R @ B, *best.widths(X, P, 0.1), None, 0.1)
    return P.argmax(1), L


def work(file):
    r = np.load(file, allow_pickle=True)[0]
    X, y, t, out = data[r["name"]], r["ytr"], r["yte"], {}
    Z0, V0 = ml.standardize(X[r["tr"]], X[r["te"]])
    Z, V = np.clip(Z0, -2, 2), np.clip(V0, -2, 2)
    P = memberships(Z, r["a"])
    g = P.argmax(1)

    def put(k, L):
        out[k] = ml.hits(g, L.argmax(1), y, t).mean()
    def put(k, L):
        out[k] = ml.hits(g, L.argmax(1), y, t)
    now = rule(Z, V, P, 0.25)
    q9 = rule(both(Z0), both(V0), P, 0.1)
    put("now (27 values, limit 2, own .25)", now)
    put("now + squares no limit", now + q9)
    for ridge in (0.03, 0.1, 0.3):
        q = ridged(both(Z0), both(V0), P, 0.1, ridge)
        put("squares no limit, ridge %.2f" % ridge, q)
        put("now + squares no limit, ridge %.2f" % ridge, now + q)
        put("27 values limit 2, ridge %.2f" % ridge, ridged(Z, V, P, 0.25, ridge))
    for rounds in (2, 5, 15):
        a, L = pair(Z, V, both(Z0), both(V0), P, rounds)
        out["both rules, %d rounds together" % rounds] = ml.hits(a, L.argmax(1), y, t)
    out["rows"] = r["te"]
    return r["name"], r["seed"], out


if __name__ == "__main__":
    sets = ("rqa", "autocorr") + EASY
    jobs = [(n, s, f) for s in (6, 7, 8) for f in range(9) for n in ("rqa", "autocorr")]
    jobs += [(n, s, f) for s in (4, 5) for f in range(9) for n in EASY]
    with ProcessPoolExecutor(2) as pool:
        made = sum(pool.map(make, jobs, chunksize=1))
        t1 = time.time() - T0
        files = sorted(glob.glob(OLD + "/*.npy") + glob.glob(STORE + "/*.npy"))
        seen = {}
        for f in files:
            seen[os.path.basename(f)] = f
        got = list(pool.map(work, seen.values(), chunksize=2))
    print("new starts %d in %.0f s, all %.0f s, folds %s" % (made, t1, time.time() - T0, {s: sum(g[0] == s for g in got) for s in sets}))
    child = ml.load("rqa")[2]
    names = {c: i for i, c in enumerate(dict.fromkeys(child))}
    who = np.array([names[c] for c in child])
    print("%-36s %7s %7s %7s | %7s %7s %7s | %7s | difference by child: two sets, five sets" % ("", "rqa", "autoc", "mean", *EASY, "five"))
    table = {}
    for k in got[0][2]:
        if k == "rows":
            continue
        M = np.zeros((5, len(names)))
        for i, s in enumerate(sets):
            hit, n = np.zeros(len(names)), np.zeros(len(names))
            for g in got:
                if g[0] == s:
                    np.add.at(hit, who[g[2]["rows"]], g[2][k])
                    np.add.at(n, who[g[2]["rows"]], 1)
            M[i] = hit / n
        table[k] = M
        d2, d5 = (M - table["now (27 values, limit 2, own .25)"])[:2].mean(0), (M - table["now (27 values, limit 2, own .25)"]).mean(0)
        se = lambda d: d.std(ddof=1) / np.sqrt(len(d))
        print("%-36s %.4f  %.4f  %.4f | %.4f  %.4f  %.4f | %.4f | %+.4f (%.4f)  %+.4f (%.4f)" % (
            k, *M[:2].mean(1), M[:2].mean(), *M[2:].mean(1), M.mean(), d2.mean(), se(d2), d5.mean(), se(d5)))

```

```
script: scripts/step05.py
exit code: 0   time: 16.51 s
--- stdout ---
new starts 0 in 0 s, all 16 s, folds {'rqa': 54, 'autocorr': 54, 'spectr': 27, 'mix': 26, 'tsfresh': 26}
                                         rqa   autoc    mean |  spectr     mix tsfresh |    five | difference by child: two sets, five sets
now (27 values, limit 2, own .25)    0.9363  0.9819  0.9591 | 0.9961  0.9927  0.9961 | 0.9806 | +0.0000 (0.0000)  +0.0000 (0.0000)
now + squares no limit               0.9375  0.9846  0.9610 | 0.9977  0.9942  0.9961 | 0.9820 | +0.0019 (0.0019)  +0.0014 (0.0012)
squares no limit, ridge 0.03         0.9333  0.9877  0.9605 | 0.9969  0.9927  0.9946 | 0.9810 | +0.0014 (0.0039)  +0.0004 (0.0021)
now + squares no limit, ridge 0.03   0.9371  0.9892  0.9632 | 0.9977  0.9942  0.9977 | 0.9832 | +0.0041 (0.0026)  +0.0025 (0.0013)
27 values limit 2, ridge 0.03        0.9329  0.9796  0.9562 | 0.9969  0.9942  0.9961 | 0.9799 | -0.0029 (0.0024)  -0.0007 (0.0010)
squares no limit, ridge 0.10         0.9329  0.9877  0.9603 | 0.9969  0.9927  0.9946 | 0.9809 | +0.0012 (0.0041)  +0.0003 (0.0022)
now + squares no limit, ridge 0.10   0.9375  0.9888  0.9632 | 0.9985  0.9934  0.9977 | 0.9832 | +0.0041 (0.0026)  +0.0025 (0.0014)
27 values limit 2, ridge 0.10        0.9329  0.9796  0.9562 | 0.9954  0.9942  0.9969 | 0.9798 | -0.0029 (0.0025)  -0.0008 (0.0012)
squares no limit, ridge 0.30         0.9282  0.9869  0.9576 | 0.9954  0.9927  0.9958 | 0.9798 | -0.0015 (0.0045)  -0.0008 (0.0025)
now + squares no limit, ridge 0.30   0.9371  0.9880  0.9626 | 0.9977  0.9927  0.9977 | 0.9826 | +0.0035 (0.0027)  +0.0020 (0.0015)
27 values limit 2, ridge 0.30        0.9306  0.9776  0.9541 | 0.9954  0.9942  0.9969 | 0.9789 | -0.0050 (0.0026)  -0.0017 (0.0014)
both rules, 2 rounds together        0.9379  0.9880  0.9630 | 0.9977  0.9927  0.9934 | 0.9819 | +0.0039 (0.0030)  +0.0013 (0.0018)
both rules, 5 rounds together        0.9383  0.9880  0.9632 | 0.9969  0.9927  0.9907 | 0.9813 | +0.0041 (0.0030)  +0.0007 (0.0019)
both rules, 15 rounds together       0.9387  0.9869  0.9628 | 0.9969  0.9927  0.9907 | 0.9812 | +0.0037 (0.0030)  +0.0005 (0.0020)

```

## run_python complete file: seven groups, time, new rows one by one

```python
"""The complete file: seven groups, time, one seed of the scorer; the placing on stored starts."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import time

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_112")
import method
import movement_lab as ml

t = time.time()
print("scorer, rqa, seed 1:", ml.score(method.cluster, sets=("rqa",), seeds=(1,), jobs=2), "%.0f s" % (time.time() - t))
X, y, child = ml.load("autocorr")
te = np.asarray(ml.folds(child, 4)[2])
tr = np.setdiff1d(np.arange(len(X)), te)
Z, V = ml.standardize(X[tr], X[te])
a, b = method.cluster(Z, V, 4)
one = np.array([method.cluster(Z, V[[i]], 4)[1][0] for i in (0, 17, 40)])
print("groups", len(np.unique(a)), "new rows one by one the same:", np.array_equal(one, b[[0, 17, 40]]), "accuracy of this fold", ml.hits(a, b, y[tr], y[te]).mean())

```

```
script: scripts/step06.py
exit code: 0   time: 21.92 s
--- stdout ---
scorer, rqa, seed 1: {'rqa': 0.9236111111111112, 'mean': 0.9236111111111112} 15 s
groups 7 new rows one by one the same: True accuracy of this fold 0.9583333333333334

```

## score new rows are placed by two rules: the present mixture and the same rule on values and squares (small ridge); squares take no part in the learning rounds

```python
"""Two rules place the new rows, one of them sees the squares.

Up to the mixture nothing is new: maps link the training rows, many cuts vote for seven groups,
and a Gaussian mixture in which every group has a scatter of its own refines them. New is the
placing. A second rule learns from the final probabilities of the training rows, but it sees 54
columns: the values (without the limit) and half their squares. A square says how far a segment
lies from the child's mean on either side, so two tasks with the same mean and another spread
come apart. A new row goes to the group with the largest sum of the two log densities. The
squares do not take part in the learning rounds: there they let the groups drift."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20
RUNS, SCALES, STARTS = 28, (16, 20, 24, 28, 32, 36, 40), 3
OWN, ROUNDS = 0.25, 15
OWN_SQUARES, RIDGE = 0.1, 0.1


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
    """Probabilities of the rows after the mixture that starts from the groups lab."""
    P = np.eye(lab.max() + 1)[lab]
    for _ in range(rounds):
        L = density(Y, *widths(Y, P), P)
        P = np.exp(L - L.max(1, keepdims=True))
        P = P[:, P.sum(0) > 1]                                        # a group without rows is dropped
        P /= P.sum(1, keepdims=True)
    return P


def squares(Z):
    """The values and half their squares, 54 columns."""
    return np.hstack([Z, 0.5 * Z ** 2])


def second_rule(Q, R, P, own=OWN_SQUARES, ridge=RIDGE):
    """Log of share times density of the new rows R, learned from the training rows Q with the
    probabilities P. The ridge is needed because a value and its square say nearly the same."""
    n, m, C = widths(Q, P, own)
    return density(R, n, m, C + ridge * np.trace(C.mean(0)) / len(C[0]) * np.eye(len(C[0])))


def cluster(Ztr, Zte, seed):
    Qtr, Qte = squares(Ztr), squares(Zte)
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, Y = second_round(Ztr, seed)
    lab = np.unique(agree(many_cuts(space(S), Y, seed)), return_inverse=True)[1]
    A = units(Ztr, lab)[0]
    Ytr, Yte = Ztr @ A, Zte @ A
    P = mixture(Ytr, lab)
    model = widths(Ytr, P)
    return density(Ytr, *model, P).argmax(1), (density(Yte, *model) + second_rule(Qtr, Qte, P)).argmax(1)

```

```
mean 0.9635, best so far 0.9612 on the same seeds: +0.0023 (standard error 0.0022; children better / worse: 9 / 5)
  rqa       0.9387  (-0.0017)
  autocorr  0.9884  (+0.0064)
time 68.7 s. Score calls left: 2.
```

## Summary

```
Built: values and half their squares (54 columns), but only for placing the new rows. The mixture on the 27 values learns the groups as before; then a second rule of the same kind (own share 0.1, a ridge of 0.1 of the mean variance, values without the limit of 2 sd) learns from the final probabilities of the training rows, and a new row goes to the group with the largest sum of both log densities. Deviation from the idea: the squares take no part in the learning rounds and the present rule keeps its vote. Reason (tested on seeds 3 to 5): with squares inside the mixture the groups drift, rqa falls from 0.938 to 0.908 to 0.934 depending on own share and limit, also when it starts from the true tasks; autocorr stays the same. Score: 0.9635 against 0.9612, +0.0023 (standard error 0.0022, children better / worse 9 / 5), autocorr +0.0064, rqa -0.0017. One look only. This is a small gain and not proven by itself. On other seeds it looks the same: seeds 3 to 8 two sets +0.0041 (standard error 0.0026), autocorr 0.989 against 0.982, rqa 0.938 against 0.936; seeds 3 to 5 all five sets +0.0025 (0.0013), no set loses. These numbers are a little too good, because about 35 versions of the placing rule were compared on the same folds; the ridge was taken from the middle of a flat stretch (0.03 to 0.3 give 0.963, 0.963, 0.963). Each rule alone is weaker than the sum (present rule 0.9591, squares 0.9603, both 0.9632). Why it helps: the squares give a border that is curved in every single feature with only few extra numbers, and the errors of the two rules differ (tested only through the sum being better than both). Why rqa gains nothing: the names that teach the second rule are wrong for the same 6% of the training rows (guess). Nothing else failed technically.
```

