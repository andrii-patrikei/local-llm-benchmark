# Two translators teach each other

Keep everything up to the voted groups. Then let two different rules learn together for 10 to 15 rounds: (1) the present mixture; (2) a kernel rule: Y = Ztr @ A in units of the scatter inside the current groups, K = exp(-d^2 / (2 * 27 * h^2)) with the squared Euclidean distance d^2 between rows of Y and h about 1, ridge regression F = K (K + 0.3 I)^(-1) M of the group memberships M (one column per group), for training rows in the leave-one-out form (F_i - H_ii M_i) / (1 - H_ii) with H = K (K + 0.3 I)^(-1). In every round a training row on which both rules name the same group is trusted: only these rows enter the shares, means and scatters of the mixture and the memberships M of the kernel rule in the next round, the disputed rows have weight 0 there but are judged again every round. At the end every training row and every new row gets the group with the largest sum of the two votes (probability of the mixture plus the kernel score cut to 0..1 and scaled to sum 1).

Why: With known labels the kernel rule is better than the mixture in rqa (0.965 against 0.955), and the mixture alone drifts from the true tasks to 0.941 because doubtful bench jumps enter the shuttle and cone groups and widen them. If the doubtful rows do not teach, the narrow groups stay narrow and the drift has no fuel.

## run_python two rules together against the mixture alone, on stored starts of seeds 3 to 5 (again, the first run was interrupted)

```python
"""Two rules together against the mixture alone, stored starting groups of seeds 3 to 5; and the
same started from the true tasks (diagnosis: does the pair drift less?)."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import glob
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_111")
import movement_lab as ml
import two
from two import best

STORE = "/home/claude/desks/opus/idea_109/store"
EASY = ("spectr", "mix", "tsfresh")


def work(file):
    r = np.load(file, allow_pickle=True)[0]
    Z, V, y, t = r["Ztr"], r["Zte"], r["ytr"], r["yte"]
    out = {}

    def put(k, a, b):
        out[k] = ml.hits(a, b, y, t).mean(), ml.hits(a, a, y, y).mean()
    for start, lab in (("ours ", np.unique(r["a"], return_inverse=True)[1]), ("truth", y - 1)):
        A = best.units(Z, lab)[0]
        a, model = best.mixture(Z @ A, lab)
        put(start + " mixture (now)", a, best.density(V @ A, *model).argmax(1))
        for mode in ("trust", "sum", "kernel"):
            for h in (0.7, 1.0):
                p1, p2, q1, q2, w = two.learn(Z, V, lab, h=h, mode=mode)
                put("%s %-6s h %.1f sum of both" % (start, mode, h), (p1 + p2).argmax(1), (q1 + q2).argmax(1))
                if mode == "trust" and h == 1.0:
                    put(start + " trust  h 1.0 only mixture", p1.argmax(1), q1.argmax(1))
                    put(start + " trust  h 1.0 only kernel", p2.argmax(1), q2.argmax(1))
                    out["_disputed " + start] = 1 - w.mean()
    return r["name"], out


if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(2) as pool:
        got = list(pool.map(work, sorted(glob.glob(STORE + "/*.npy")), chunksize=2))
    sets = ("rqa", "autocorr") + EASY
    print("%.0f s, folds %s" % (time.time() - t0, {s: sum(g[0] == s for g in got) for s in sets}))
    print("%-34s %7s %7s %7s | %7s %7s %7s | training rows %7s %7s" % ("", "rqa", "autoc", "mean", *EASY, "rqa", "autoc"))
    for k in got[0][1]:
        if k[0] == "_":
            print(k, {s: np.round(np.mean([g[1][k] for g in got if g[0] == s]), 3) for s in sets})
            continue
        te = [np.mean([g[1][k][0] for g in got if g[0] == s]) for s in sets]
        tr = [np.mean([g[1][k][1] for g in got if g[0] == s]) for s in sets]
        print("%-34s %.4f  %.4f  %.4f | %.4f  %.4f  %.4f |               %.4f  %.4f" % (k, te[0], te[1], np.mean(te[:2]), *te[2:], tr[0], tr[1]))

```

```
script: scripts/step02.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python two rules together against the mixture alone, stops when nothing changes, fewer variants

```python
"""Two rules together against the mixture alone, stored starting groups of seeds 3 to 5; and the
same started from the true tasks (diagnosis: does the pair drift less?)."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import glob
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_111")
import movement_lab as ml
import two
from two import best

STORE = "/home/claude/desks/opus/idea_109/store"
EASY = ("spectr", "mix", "tsfresh")


T0 = time.time()


def work(file):
    if time.time() - T0 > 100:
        return None
    r = np.load(file, allow_pickle=True)[0]
    Z, V, y, t = r["Ztr"], r["Zte"], r["ytr"], r["yte"]
    out = {}

    def put(k, a, b):
        out[k] = ml.hits(a, b, y, t).mean(), ml.hits(a, a, y, y).mean()
    for start, lab in (("ours ", np.unique(r["a"], return_inverse=True)[1]), ("truth", y - 1)):
        A = best.units(Z, lab)[0]
        a, model = best.mixture(Z @ A, lab)
        put(start + " mixture (now)", a, best.density(V @ A, *model).argmax(1))
        if start == "truth" and r["name"] in EASY:
            continue
        for mode, h in (("trust", 1.0), ("trust", 0.7), ("sum", 1.0), ("kernel", 1.0)):
            if True:
                p1, p2, q1, q2, w = two.learn(Z, V, lab, h=h, mode=mode)
                put("%s %-6s h %.1f sum of both" % (start, mode, h), (p1 + p2).argmax(1), (q1 + q2).argmax(1))
                if mode == "trust" and h == 1.0:
                    put(start + " trust  h 1.0 only mixture", p1.argmax(1), q1.argmax(1))
                    put(start + " trust  h 1.0 only kernel", p2.argmax(1), q2.argmax(1))
                    out["_disputed " + start] = 1 - w.mean()
    return r["name"], out


if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(2) as pool:
        files = sorted(glob.glob(STORE + "/*.npy"), key=lambda f: (os.path.basename(f).split("_")[1:], f))
        got = [g for g in pool.map(work, files, chunksize=1) if g]
    sets = ("rqa", "autocorr") + EASY
    print("%.0f s, folds %s" % (time.time() - t0, {s: sum(g[0] == s for g in got) for s in sets}))
    print("%-34s %7s %7s %7s | %7s %7s %7s | training rows %7s %7s" % ("", "rqa", "autoc", "mean", *EASY, "rqa", "autoc"))
    for k in next(g for g in got if g[0] == "rqa")[1]:
        if k[0] == "_":
            print(k, {s: np.round(np.mean([g[1][k] for g in got if g[0] == s and k in g[1]] or [np.nan]), 3) for s in sets})
            continue
        te = [np.mean([g[1][k][0] for g in got if g[0] == s and k in g[1]] or [np.nan]) for s in sets]
        tr = [np.mean([g[1][k][1] for g in got if g[0] == s and k in g[1]] or [np.nan]) for s in sets]
        print("%-34s %.4f  %.4f  %.4f | %.4f  %.4f  %.4f |               %.4f  %.4f" % (k, te[0], te[1], np.mean(te[:2]), *te[2:], tr[0], tr[1]))

```

```
script: scripts/step03.py
exit code: 0   time: 52.93 s
--- stdout ---
53 s, folds {'rqa': 29, 'autocorr': 27, 'spectr': 9, 'mix': 9, 'tsfresh': 9}
                                       rqa   autoc    mean |  spectr     mix tsfresh | training rows     rqa   autoc
ours  mixture (now)                0.9325  0.9830  0.9577 | 0.9977  0.9931  0.9954 |               0.9390  0.9803
ours  trust  h 1.0 sum of both     0.9318  0.9823  0.9570 | 0.9977  0.9931  0.9977 |               0.9362  0.9796
ours  trust  h 1.0 only mixture    0.9325  0.9823  0.9574 | 0.9977  0.9931  0.9977 |               0.9366  0.9793
ours  trust  h 1.0 only kernel     0.9260  0.9807  0.9534 | 0.9977  0.9931  1.0000 |               0.9334  0.9810
_disputed ours  {'rqa': np.float64(0.01), 'autocorr': np.float64(0.006), 'spectr': np.float64(0.0), 'mix': np.float64(0.001), 'tsfresh': np.float64(0.001)}
ours  trust  h 0.7 sum of both     0.9318  0.9823  0.9570 | 0.9977  0.9931  0.9954 |               0.9363  0.9794
ours  sum    h 1.0 sum of both     0.9289  0.9823  0.9556 | 0.9977  0.9931  0.9977 |               0.9368  0.9797
ours  kernel h 1.0 sum of both     0.9289  0.9846  0.9567 | 0.9977  0.9931  0.9954 |               0.9344  0.9802
truth mixture (now)                0.9375  0.9830  0.9603 | 0.9977  0.9954  0.9954 |               0.9438  0.9810
truth trust  h 1.0 sum of both     0.9397  0.9823  0.9610 | nan  nan  nan |               0.9432  0.9794
truth trust  h 1.0 only mixture    0.9404  0.9823  0.9613 | nan  nan  nan |               0.9433  0.9791
truth trust  h 1.0 only kernel     0.9332  0.9807  0.9569 | nan  nan  nan |               0.9409  0.9814
_disputed truth {'rqa': np.float64(0.011), 'autocorr': np.float64(0.007), 'spectr': np.float64(nan), 'mix': np.float64(nan), 'tsfresh': np.float64(nan)}
truth trust  h 0.7 sum of both     0.9375  0.9823  0.9599 | nan  nan  nan |               0.9444  0.9795
truth sum    h 1.0 sum of both     0.9353  0.9815  0.9584 | nan  nan  nan |               0.9433  0.9799
truth kernel h 1.0 sum of both     0.9404  0.9846  0.9625 | nan  nan  nan |               0.9452  0.9802

```

## run_python rows with a small lead of the kernel rule do not teach either (5 to 30 percent)

```python
"""Two rules together against the mixture alone, stored starting groups of seeds 3 to 5; and the
same started from the true tasks (diagnosis: does the pair drift less?)."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import glob
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "/home/claude/desks/opus/idea_111")
import movement_lab as ml
import two
from two import best

STORE = "/home/claude/desks/opus/idea_109/store"
EASY = ("spectr", "mix", "tsfresh")


T0 = time.time()


def work(file):
    if time.time() - T0 > 100:
        return None
    r = np.load(file, allow_pickle=True)[0]
    Z, V, y, t = r["Ztr"], r["Zte"], r["ytr"], r["yte"]
    out = {}

    def put(k, a, b):
        out[k] = ml.hits(a, b, y, t).mean(), ml.hits(a, a, y, y).mean()
    for start, lab in (("ours ", np.unique(r["a"], return_inverse=True)[1]), ("truth", y - 1)):
        A = best.units(Z, lab)[0]
        a, model = best.mixture(Z @ A, lab)
        put(start + " mixture (now)", a, best.density(V @ A, *model).argmax(1))
        if start == "truth" and r["name"] in EASY:
            continue
        for doubt in (0.05, 0.1, 0.2, 0.3):
            p1, p2, q1, q2, w = two.learn(Z, V, lab, doubt=doubt)
            put("%s doubt %.2f sum of both" % (start, doubt), (p1 + p2).argmax(1), (q1 + q2).argmax(1))
            put("%s doubt %.2f only mixture" % (start, doubt), p1.argmax(1), q1.argmax(1))
            put("%s doubt %.2f only kernel" % (start, doubt), p2.argmax(1), q2.argmax(1))
            g = p1.argmax(1)
            name = ml.name_groups(g, y)[g]
            out["_right names among teachers, %s doubt %.2f" % (start, doubt)] = (name == y)[w > 0].mean()
    return r["name"], out


if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(2) as pool:
        files = sorted(glob.glob(STORE + "/*.npy"), key=lambda f: (os.path.basename(f).split("_")[1:], f))
        got = [g for g in pool.map(work, files, chunksize=1) if g]
    sets = ("rqa", "autocorr") + EASY
    print("%.0f s, folds %s" % (time.time() - t0, {s: sum(g[0] == s for g in got) for s in sets}))
    print("%-34s %7s %7s %7s | %7s %7s %7s | training rows %7s %7s" % ("", "rqa", "autoc", "mean", *EASY, "rqa", "autoc"))
    for k in next(g for g in got if g[0] == "rqa")[1]:
        if k[0] == "_":
            print(k, {s: np.round(np.mean([g[1][k] for g in got if g[0] == s and k in g[1]] or [np.nan]), 3) for s in sets})
            continue
        te = [np.mean([g[1][k][0] for g in got if g[0] == s and k in g[1]] or [np.nan]) for s in sets]
        tr = [np.mean([g[1][k][1] for g in got if g[0] == s and k in g[1]] or [np.nan]) for s in sets]
        print("%-34s %.4f  %.4f  %.4f | %.4f  %.4f  %.4f |               %.4f  %.4f" % (k, te[0], te[1], np.mean(te[:2]), *te[2:], tr[0], tr[1]))

```

```
script: scripts/step04.py
exit code: 0   time: 33.89 s
--- stdout ---
34 s, folds {'rqa': 29, 'autocorr': 27, 'spectr': 9, 'mix': 9, 'tsfresh': 9}
                                       rqa   autoc    mean |  spectr     mix tsfresh | training rows     rqa   autoc
ours  mixture (now)                0.9325  0.9830  0.9577 | 0.9977  0.9931  0.9954 |               0.9390  0.9803
ours  doubt 0.05 sum of both       0.9318  0.9807  0.9562 | 0.9907  0.9861  0.9907 |               0.9368  0.9793
ours  doubt 0.05 only mixture      0.9318  0.9807  0.9562 | 0.9907  0.9861  0.9907 |               0.9373  0.9790
ours  doubt 0.05 only kernel       0.9231  0.9745  0.9488 | 0.9907  0.9861  0.9884 |               0.9321  0.9762
_right names among teachers, ours  doubt 0.05 {'rqa': np.float64(0.96), 'autocorr': np.float64(0.994), 'spectr': np.float64(1.0), 'mix': np.float64(0.998), 'tsfresh': np.float64(1.0)}
ours  doubt 0.10 sum of both       0.9282  0.9784  0.9533 | 0.9907  0.9884  0.9861 |               0.9355  0.9778
ours  doubt 0.10 only mixture      0.9289  0.9792  0.9540 | 0.9907  0.9884  0.9861 |               0.9357  0.9779
ours  doubt 0.10 only kernel       0.9246  0.9730  0.9488 | 0.9907  0.9884  0.9838 |               0.9311  0.9745
_right names among teachers, ours  doubt 0.10 {'rqa': np.float64(0.97), 'autocorr': np.float64(0.998), 'spectr': np.float64(1.0), 'mix': np.float64(0.998), 'tsfresh': np.float64(1.0)}
ours  doubt 0.20 sum of both       0.9325  0.9730  0.9527 | 0.9861  0.9745  0.9838 |               0.9355  0.9748
ours  doubt 0.20 only mixture      0.9325  0.9730  0.952
... [100 characters cut] ...

ours  doubt 0.30 only kernel       0.9152  0.9606  0.9379 | 0.9815  0.9745  0.9792 |               0.9242  0.9624
_right names among teachers, ours  doubt 0.30 {'rqa': np.float64(0.978), 'autocorr': np.float64(1.0), 'spectr': np.float64(1.0), 'mix': np.float64(1.0), 'tsfresh': np.float64(1.0)}
truth mixture (now)                0.9375  0.9830  0.9603 | 0.9977  0.9954  0.9954 |               0.9438  0.9810
truth doubt 0.05 sum of both       0.9382  0.9807  0.9595 | nan  nan  nan |               0.9427  0.9785
truth doubt 0.05 only mixture      0.9389  0.9807  0.9598 | nan  nan  nan |               0.9437  0.9785
truth doubt 0.05 only kernel       0.9332  0.9745  0.9539 | nan  nan  nan |               0.9385  0.9756
_right names among teachers, truth doubt 0.05 {'rqa': np.float64(0.969), 'autocorr': np.float64(0.994), 'spectr': np.float64(nan), 'mix': np.float64(nan), 'tsfresh': np.float64(nan)}
truth doubt 0.10 sum of both       0.9368  0.9784  0.9576 | nan  nan  nan |               0.9422  0.9779
truth doubt 0.10 only mixture      0.9368  0.9792  0.9580 | nan  nan  nan |               0.9428  0.9779
truth doubt 0.10 only kernel       0.9318  0.9745  0.9531 | nan  nan  nan |               0.9398  0.9754
_right names among teachers, truth doubt 0.10 {'rqa': np.float64(0.983), 'autocorr': np.float64(0.999), 'spectr': np.float64(nan), 'mix': np.float64(nan), 'tsfresh': np.float64(nan)}
truth doubt 0.20 sum of both       0.9389  0.9738  0.9564 | nan  nan  nan |               0.9414  0.9746
truth doubt 0.20 only mixture      0.9389  0.9738  0.9564 | nan  nan  nan |               0.9414  0.9748
truth doubt 0.20 only kernel       0.9339  0.9676  0.9508 | nan  nan  nan |               0.9376  0.9692
_right names among teachers, truth doubt 0.20 {'rqa': np.float64(0.983), 'autocorr': np.float64(0.999), 'spectr': np.float64(nan), 'mix': np.float64(nan), 'tsfresh': np.float64(nan)}
truth doubt 0.30 sum of both       0.9246  0.9715  0.9480 | nan  nan  nan |               0.9313  0.9700
truth doubt 0.30 only mixture      0.9246  0.9722  0.9484 | nan  nan  nan |               0.9312  0.9701
truth doubt 0.30 only kernel       0.9224  0.9614  0.9419 | nan  nan  nan |               0.9302  0.9617
_right names among teachers, truth doubt 0.30 {'rqa': np.float64(0.985), 'autocorr': np.float64(1.0), 'spectr': np.float64(nan), 'mix': np.float64(nan), 'tsfresh': np.float64(nan)}

```

## score mixture and kernel rule learn together from the rows on which both agree, sum of both votes at the end

```python
"""Two rules teach each other.

Up to the vote of the 28 cuts nothing is new. After it two rules learn together: the Gaussian
mixture (every group has a mean and a scatter) and a kernel rule (every row is named by the
rows around it, ridge regression of the group memberships). Only the training rows on which
both agree teach in the next round, every row is always judged without itself. At the end a
row gets the group with the largest sum of the two votes."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20
RUNS, SCALES, STARTS = 28, (16, 20, 24, 28, 32, 36, 40), 3
OWN, ROUNDS, REACH, RIDGE = 0.25, 12, 1.0, 0.3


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


def soft(L):
    """Probabilities from the logs of share times density."""
    P = np.exp(L - L.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def share(F):
    """Kernel scores cut to 0..1, every row with sum 1."""
    F = np.clip(F, 0, 1)
    return F / np.maximum(F.sum(1, keepdims=True), 1e-9)


def gram(A, B):
    """Kernel between the rows of A and B, in units of the scatter inside the groups."""
    d = (A * A).sum(1)[:, None] + (B * B).sum(1) - 2 * A @ B.T
    return np.exp(-np.maximum(d, 0) / (2 * A.shape[1] * REACH ** 2))


def judge(Z, V, lab, w):
    """Both rules learn from the training rows with w = 1. Votes of the mixture and the kernel
    rule for the training rows Z (each judged without itself) and for the new rows V."""
    G = lab.max() + 1
    M, t = np.eye(G)[lab] * w[:, None], np.flatnonzero(w)
    A = units(Z[t], lab[t])[0]
    Y, B = Z @ A, V @ A
    model = widths(Y, M)
    K = gram(Y[t], Y[t])
    R = np.linalg.inv(K + RIDGE * np.eye(len(t)))
    C = R @ (M[t] - 1 / G)
    F, h = gram(Y, Y[t]) @ C, (K * R).sum(1)[:, None]                 # h: weight of a row in its own score
    F[t] = (F[t] - h * (M[t] - 1 / G)) / (1 - h)
    return soft(density(Y, *model, M)), share(F + 1 / G), soft(density(B, *model)), share(gram(B, Y[t]) @ C + 1 / G)


def together(Z, V, lab, rounds=ROUNDS):
    """The two rules start from the groups lab and learn from the rows on which they agree."""
    G, w = lab.max() + 1, np.ones(len(lab))
    for _ in range(rounds):
        p, k, _, _ = judge(Z, V, lab, w)
        new, both = p.argmax(1), (p.argmax(1) == k.argmax(1)).astype(float)
        same = np.array_equal(new, lab) and np.array_equal(both, w)
        if same or np.bincount(new[both > 0], minlength=G).min() < 5:
            break
        lab, w = new, both
    p, k, q, j = judge(Z, V, lab, w)
    return (p + k).argmax(1), (q + j).argmax(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, Y = second_round(Ztr, seed)
    return together(Ztr, Zte, np.unique(agree(many_cuts(space(S), Y, seed)), return_inverse=True)[1])

```

```
mean 0.9595, best so far 0.9612 on the same seeds: -0.0017 (standard error 0.0009; children better / worse: 1 / 6)
  rqa       0.9375  (-0.0029)
  autocorr  0.9815  (-0.0006)
time 73.9 s. Score calls left: 2.
```

## Summary

```
Built as written: after the vote of the cuts the mixture (own scatter 0.25) and a kernel rule (ridge regression of the group memberships, h 1, ridge 0.3, leave-one-out) learn together for at most 12 rounds, only rows with the same name from both teach, and the sum of both votes decides. Score: 0.9595 against 0.9612, -0.0017 (standard error 0.0009, children better / worse 1 / 6), rqa -0.0029, autocorr -0.0006. On other seeds (3 to 5) also no gain: 0.9570 against 0.9577. So the idea does not help. Reasons, both tested on seeds 3 to 5: (1) The two translators are not independent. The kernel rule learns from the names that the mixture gave, so they disagree on only 1% of the rows in rqa and 0.6% in autocorr, and almost nothing is left out. (2) The assumption behind the idea is wrong. When the rows with the smallest lead are left out as well (5, 10, 20, 30%), the names among the teaching rows get cleaner (rqa 0.96 to 0.98 right, autocorr 0.994 to 1.0), but the new rows get worse step by step (mean 0.956, 0.953, 0.953 and lower at 30%), in the easy sets too. The doubtful rows are the ones that tell how wide a group is; without them the groups are too narrow just where the borders run. The same holds when the learning starts from the true tasks (0.960 for the mixture, 0.958 with 10% left out). The kernel rule alone, taught by our groups, is weaker than the mixture in rqa (0.929 against 0.933) and slightly better in autocorr (0.985 against 0.983); its lead with known labels comes from the labels, not from the rule. Technical note: the run was interrupted once by a restart of the computer and one run hit the limit of 120 s, nothing else.
```

