# Many cuts at several scales vote

Keep the vote matrix S, but repeat the cut and the merge 25 times with a different seed of kmeans and a different number of small groups each time (16, 20, 24, 28, 32, 36, 40 in turn), every time down to 7 groups for the training rows and the new rows. Take as reference the run whose training groups agree best with all other runs (highest mean share of pairs of training rows that both runs treat alike, together in both or apart in both). Rename the groups of every run: a group gets the number of the reference group with which it shares most training rows. Every training row and every new row then gets the number that it received most often in the 25 runs.

Why: One cut with one number of small groups depends on chance: in some folds a small group that mixes cone shuffle run and bench jumping pulls the two tasks together. Such errors differ from run to run, while the borders between real tasks come back at every scale, so the majority keeps the right ones.

## run_python one cut against many cuts, three seeds that the scorer does not use

```python
"""One cut against many cuts. The votes of both rounds are kept in files for later runs."""
import os
import sys
import time

import numpy as np
from movement_lab import folds, hits, load, name_groups, standardize
import idea

HERE = "/home/claude/desks/opus/idea_108"


def stage(s, seed, i):
    """everything up to the votes of both rounds, for one fold"""
    X, y, child = load(s)
    te = folds(child, seed)[i]
    tr = np.setdiff1d(np.arange(len(y)), te)
    f = os.path.join(HERE, f"stage_{s}_{seed}_{i}.npz")
    if not os.path.exists(f):
        A, B = standardize(X[tr], X[te])
        A, B = np.clip(A, -2, 2), np.clip(B, -2, 2)
        S, T, P, Q = idea.second_round(A, B, seed)
        np.savez(f, S=S.astype(np.float32), T=T.astype(np.float32), P=P, Q=Q, A=A, B=B)
    with np.load(f) as q:
        d = {k: q[k].astype(float) for k in q.files}
    return d, y[tr].astype(int), y[te].astype(int), child[tr], child[te]


def table(res, sets, base="now"):
    for name in [k[1] for k in res if k[0] == sets[0]]:
        line, all_v, all_n = name.ljust(24), [], []
        for s in sets:
            v, now = np.array(res[s, name]), np.array(res[s, base])
            all_v.append(v)
            all_n.append(now)
            line += f" {s} {v.mean():.4f} ({(v - now).mean():+.4f})"
        d = np.concatenate(all_v) - np.concatenate(all_n)
        print(line, f" all {np.concatenate(all_v).mean():.4f} ({d.mean():+.4f} +-{d.std(ddof=1) / np.sqrt(len(d)):.4f})")


if __name__ == "__main__":
    t0, res, t_cut = time.time(), {}, 0
    for seed in (11, 12, 13):
        for s in ("rqa", "autocorr"):
            for i in range(9):
                if time.time() - t0 > 108:
                    continue
                d, ya, yb, _, _ = stage(s, seed, i)
                U, V = idea.space(d["S"], d["T"])

                def note(name, a, b):
                    res.setdefault((s, name), []).append(hits(a, b, ya, yb).mean())
                a, b = idea.cut(U, V, seed)
                f = idea.merge(d["P"], a)
                note("now", f[a], f[b])
                t = time.time()
                A, B = idea.many_cuts(U, V, d["P"], seed)
                note("28 cuts, 16 to 40", *idea.agree(A, B))
                t_cut += time.time() - t
                note("14 cuts, 16 to 40", *idea.agree(A[:14], B[:14]))
                note("mean of single cuts", A[0], B[0])
                res[s, "mean of single cuts"][-1] = np.mean([hits(p, q, ya, yb).mean() for p, q in zip(A, B)])
                A, B = idea.many_cuts(U, V, d["P"], seed, runs=14, scales=(28,))
                note("14 cuts, all 28", *idea.agree(A, B))
    print("folds", len(res["rqa", "now"]), len(res["autocorr", "now"]), "seconds", round(time.time() - t0, 1), "28 cuts", round(t_cut / len(res["rqa", "now"]) / 2, 2))
    table(res, ("rqa", "autocorr"))

```

```
script: scripts/step01.py
exit code: 0   time: 110.3 s
--- stdout ---
folds 27 21 seconds 110.2 28 cuts 0.8
now                      rqa 0.9205 (+0.0000) autocorr 0.9782 (+0.0000)  all 0.9457 (+0.0000 +-0.0000)
28 cuts, 16 to 40        rqa 0.9205 (+0.0000) autocorr 0.9802 (+0.0020)  all 0.9466 (+0.0009 +-0.0021)
14 cuts, 16 to 40        rqa 0.9190 (-0.0015) autocorr 0.9802 (+0.0020)  all 0.9457 (+0.0000 +-0.0020)
mean of single cuts      rqa 0.9097 (-0.0108) autocorr 0.9728 (-0.0054)  all 0.9373 (-0.0084 +-0.0021)
14 cuts, all 28          rqa 0.9190 (-0.0015) autocorr 0.9792 (+0.0010)  all 0.9453 (-0.0004 +-0.0019)

```

## run_python what is still wrong with one cut and with many cuts, against the same rule with labels

```python
"""What is still wrong in rqa, for one cut and for many cuts? How often does a task have no group?"""
import time

import numpy as np
from movement_lab import name_groups
import idea
from test1 import stage

np.set_printoptions(linewidth=150)


def rule(Z, lab, ridge=0.01):
    n = np.bincount(lab)
    m = np.stack([Z[lab == g].mean(0) for g in range(len(n))])
    P = (Z - m[lab]).T @ (Z - m[lab]) / (len(Z) - len(m))
    w = np.linalg.solve(P + ridge * np.trace(P) / len(P) * np.eye(len(P)), m.T)
    return w, np.log(n / len(Z)) - 0.5 * (m.T * w).sum(0)


t0 = time.time()
for s, seeds in (("rqa", (11, 12, 13)), ("autocorr", (11, 12))):
    C = {k: np.zeros((8, 8), int) for k in ("one cut", "28 cuts", "rule with labels")}
    lost, both, alone, folds_right = [], 0, 0, []
    for seed in seeds:
        for i in range(9):
            d, ya, yb, _, _ = stage(s, seed, i)
            U, V = idea.space(d["S"], d["T"])
            a, b = idea.cut(U, V, seed)
            f = idea.merge(d["P"], a)
            n1 = name_groups(f[a], ya)
            p1 = n1[f[b]]
            a2, b2 = idea.agree(*idea.many_cuts(U, V, d["P"], seed))
            n2 = name_groups(a2, ya)
            p2 = n2[b2]
            w, c = rule(d["A"], ya - 1)
            p3 = (d["B"] @ w + c).argmax(1) + 1
            for k, p in zip(C, (p1, p2, p3)):
                np.add.at(C[k], (yb, p), 1)
            lost.append((len(set(n1)), len(set(n2))))
            both += ((p1 != yb) & (p3 != yb)).sum()
            alone += ((p1 != yb) & (p3 == yb)).sum()
            folds_right.append((round((p1 == yb).mean(), 2), round((p2 == yb).mean(), 2), round((p3 == yb).mean(), 2)))
    print("=====", s, "tasks with a group: one cut", np.bincount([x for x, _ in lost], minlength=8)[5:], "many cuts", np.bincount([x for _, x in lost], minlength=8)[5:], "(folds with 5, 6, 7)")
    print("errors of the method that the rule with labels makes too:", both, " only the method:", alone)
    print("folds (one cut, many cuts, with labels):", " ".join(f"{a:.2f}/{b:.2f}/{c:.2f}" for a, b, c in folds_right))
    for k in C:
        print(k, "(tasks 1 to 7 in rows, given name in columns)\n", C[k][1:, 1:])
print("seconds", round(time.time() - t0, 1))

```

```
script: scripts/step02.py
exit code: 0   time: 45.33 s
--- stdout ---
===== rqa tasks with a group: one cut [ 0  0 27] many cuts [ 0  0 27] (folds with 5, 6, 7)
errors of the method that the rule with labels makes too: 62  only the method: 41
folds (one cut, many cuts, with labels): 0.94/0.88/0.96 0.98/0.98/0.98 0.92/0.92/0.92 0.92/0.92/0.94 0.94/0.94/1.00 0.85/0.85/0.90 0.96/0.96/0.98 0.94/0.96/0.96 0.85/0.83/0.88 0.85/0.90/0.94 0.96/0.98/0.96 0.88/0.88/0.92 0.96/0.96/1.00 0.94/0.94/0.96 0.92/0.92/0.92 1.00/1.00/0.98 0.85/0.85/0.92 0.90/0.90/0.92 0.98/0.98/1.00 0.92/0.94/0.98 0.90/0.90/0.94 0.90/0.90/0.96 0.98/0.96/0.98 0.88/0.88/0.90 0.96/0.96/0.98 0.90/0.90/0.92 0.92/0.92/0.90
one cut (tasks 1 to 7 in rows, given name in columns)
 [[158   0   0   0   0   0   4]
 [  0 309   3   0   0  12   0]
 [  7   4 141   9   0   0   1]
 [  0   0   0 161   0   0   1]
 [  0   0   0   2 160   0   0]
 [  0   1   0   8   0 153   0]
 [ 31   0  17   3   0   0 111]]
28 cuts (tasks 1 to 7 in rows, given name in columns)
 [[157   0   0   0   0   0   5]
 [  0 307   3   0   0  14   0]
 [  7   3 142   9   0   0   1]
 [  0   0   0 162   0   0   0]
 [  0   0   0   2 160   0   0]
 [  0   1   0   8   0 153   0]
 [ 28   0  15   7   0   0 112]]
rule with labels (tasks 1 to 7 in rows, given name in columns)
 [[159   0   2   0   0   0   1]
 [  0 314   3   0   0   7   0]
 [  6   0 144   9   0   0   3]
 [  0   0   0 162   0   0   0]
 [  0   0   0   3 159   0   0]
 [  0   0   0   3   0 159   0]
 [ 17   0  16   0   0   0 129]]
===== autocorr tasks with a group: one cut [ 0  0 18] many cuts [ 0  0 18] (folds with 5, 6, 7)
errors of the method that the rule with labels makes too: 12  only the method: 8
folds (one cut, many cuts, with labels): 0.98/1.00/1.00 1.00/1.00/1.00 0.98/1.00/1.00 0.98/0.98/1.00 0.90/0.90/0.88 0.96/0.98/0.98 1.00/1.00/0.98 0.96/0.96/0.98 0.98/0.98/0.96 0.98/0.98/1.00 1.00/1.00/0.96 0.96/0.96/0.94 1.00/1.00/0.98 1.00/1.00/0.98 0.96/0.96/0.96 1.00/1.00/1.00 0.98/0.98/0.98 0.98/0.98/0.98
one cut (tasks 1 to 7 in rows, given name in columns)
 [[104   0   2   0   0   0   2]
 [  0 210   3   1   2   0   0]
 [  1   0 104   3   0   0   0]
 [  0   0   1 107   0   0   0]
 [  0   0   0   0 108   0   0]
 [  0   0   0   3   0 105   0]
 [  1   0   1   0   0   0 106]]
28 cuts (tasks 1 to 7 in rows, given name in columns)
 [[104   0   2   0   0   0   2]
 [  0 210   3   1   2   0   0]
 [  0   0 106   2   0   0   0]
 [  0   0   1 107   0   0   0]
 [  0   0   0   0 108   0   0]
 [  0   0   0   3   0 105   0]
 [  1   0   0   0   0   0 107]]
rule with labels (tasks 1 to 7 in rows, given name in columns)
 [[104   0   2   0   0   0   2]
 [  0 212   1   1   2   0   0]
 [  2   0 104   2   0   0   0]
 [  0   0   2 106   0   0   0]
 [  0   0   0   0 108   0   0]
 [  0   0   0   8   0 100   0]
 [  0   0   0   0   0   0 108]]
seconds 45.2

```

## run_python are the wrong rows wrong in every cut, and do rules with labels get them right?

```python
"""Are the wrong rows wrong in every cut? And what would rules with labels say about the same rows (one scatter for all, own scatter, neighbours)?"""
import time

import numpy as np
from movement_lab import name_groups
import idea
from test1 import stage


def gauss(Z, lab, B, own, ridge=0.01):
    """score of the rows B for every group: common scatter (own=0) up to own scatter (own=1)"""
    n = np.bincount(lab)
    m = np.stack([Z[lab == g].mean(0) for g in range(len(n))])
    E = Z - m[lab]
    P = E.T @ E / (len(Z) - len(m))
    I = ridge * np.trace(P) / len(P) * np.eye(len(P))
    out = np.zeros((len(B), len(n)))
    for g in range(len(n)):
        C = (1 - own) * P + own * (E[lab == g].T @ E[lab == g]) / (n[g] - 1) + I
        L = np.linalg.cholesky(C)
        t = np.linalg.solve(L, (B - m[g]).T)
        out[:, g] = -0.5 * (t ** 2).sum(0) - np.log(np.diag(L)).sum() + np.log(n[g] / len(Z))
    return out


t0 = time.time()
for s in ("rqa", "autocorr"):
    right = {f"own scatter {w}": [] for w in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)}
    right["10 neighbours"] = []
    wrong_share, bench = [], {k: [] for k in ("own scatter 0.0", "own scatter 0.3")}
    for seed in (11, 12, 13):
        for i in range(9):
            if s == "autocorr" and seed == 13:
                continue
            d, ya, yb, _, _ = stage(s, seed, i)
            A, B, P, Q = d["A"], d["B"], d["P"], d["Q"]
            for w in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
                p = gauss(A, ya - 1, B, w).argmax(1) + 1
                right[f"own scatter {w}"].append((p == yb).mean())
                if f"own scatter {w}" in bench:
                    bench[f"own scatter {w}"].append((p == yb)[yb == 7].mean())
            D = np.abs(P[None] - Q[:, None]).sum(2)
            near = ya[np.argsort(D, 1)[:, :10]]
            p = np.array([np.bincount(r, minlength=8).argmax() for r in near])
            right["10 neighbours"].append((p == yb).mean())
            U, V = idea.space(d["S"], d["T"])
            R = [name_groups(a, ya)[b] != yb for a, b in zip(*idea.many_cuts(U, V, P, seed, runs=14))]
            w = np.mean(R, 0)
            wrong_share += list(w[w > 0])
    print(s, "with labels:", {k: round(float(np.mean(v)), 4) for k, v in right.items()}, "bench jumping:", {k: round(float(np.mean(v)), 3) for k, v in bench.items()})
    print("   rows that are wrong in at least one of 14 cuts:", len(wrong_share), " by the share of cuts (0-20%, 20-40%, .., 80-100%)", np.histogram(wrong_share, 5, (0, 1))[0])
print("seconds", round(time.time() - t0, 1))

```

```
script: scripts/step03.py
exit code: 0   time: 21.13 s
--- stdout ---
rqa with labels: {'own scatter 0.0': 0.946, 'own scatter 0.1': 0.9537, 'own scatter 0.2': 0.9537, 'own scatter 0.3': 0.956, 'own scatter 0.5': 0.9591, 'own scatter 0.7': 0.9552, 'own scatter 1.0': 0.9452, '10 neighbours': 0.9205} bench jumping: {'own scatter 0.0': 0.796, 'own scatter 0.3': 0.84}
   rows that are wrong in at least one of 14 cuts: 246  by the share of cuts (0-20%, 20-40%, .., 80-100%) [107  26  16  11  86]
autocorr with labels: {'own scatter 0.0': 0.9745, 'own scatter 0.1': 0.9815, 'own scatter 0.2': 0.9815, 'own scatter 0.3': 0.9826, 'own scatter 0.5': 0.9826, 'own scatter 0.7': 0.9838, 'own scatter 1.0': 0.9769, '10 neighbours': 0.9676} bench jumping: {'own scatter 0.0': 1.0, 'own scatter 0.3': 1.0}
   rows that are wrong in at least one of 14 cuts: 105  by the share of cuts (0-20%, 20-40%, .., 80-100%) [78  8  3  1 15]
seconds 21.0

```

## score 28 cuts with 16 to 40 small groups, each merged to 7, majority after renaming to the run that agrees best

```python
"""Many cuts at several scales vote.

The votes of the maps are the same as before (two rounds, the second one in units of the
scatter inside the groups). New is the end: the cut into small groups and the merging to seven
are repeated 28 times, with 16 to 40 small groups and other starts of k-means. The run that
agrees best with all others gives the names of the groups; every row gets the group that it
received most often."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20
RUNS, SCALES, STARTS = 28, (16, 20, 24, 28, 32, 36, 40), 3


def votes(Ztr, Zte, seed, maps=20, size=7, passes=200):
    """S: how much the maps link two training rows, T: a new row and a training row."""
    Ztr, Zte = np.ascontiguousarray(Ztr), np.ascontiguousarray(Zte)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T


def space(S, T, vectors=VECTORS):
    """Training rows and new rows in the space of the leading vectors, all with length 1."""
    w, U, d = top_vectors(S, vectors)
    return unit_rows(U), unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)


def cut(U, V, seed, k=SMALL, starts=10):
    """k small groups of the training rows, new rows go to the nearest centre."""
    lab, centres = kmeans(U, k, seed, starts=starts)
    used = np.unique(lab)                                             # no empty groups
    return np.searchsorted(used, lab), ((V[:, None] - centres[used][None]) ** 2).sum(2).argmin(1)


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


def many_cuts(U, V, Y, seed, runs=RUNS, scales=SCALES, starts=STARTS):
    """Groups of the training rows and the new rows in every run (runs x rows)."""
    A, B = [], []
    for r in range(runs):
        a, b = cut(U, V, 1000 * seed + r, scales[r % len(scales)], starts)
        final = merge(Y, a)
        A.append(final[a])
        B.append(final[b])
    return np.stack(A), np.stack(B)


def agree(A, B):
    """One group per row from many runs: names from the run that agrees best with the others,
    then the most frequent group."""
    same = np.stack([(a[:, None] == a).ravel() for a in A]).astype(np.float32)
    alike = same @ same.T + (1 - same) @ (1 - same).T                 # pairs that two runs treat alike
    ref = A[alike.sum(1).argmax()]
    a, b = np.zeros((len(ref), GROUPS)), np.zeros((B.shape[1], GROUPS))
    for p, q in zip(A, B):
        shared = np.zeros((GROUPS, GROUPS))
        np.add.at(shared, (p, ref), 1)
        name = shared.argmax(1)
        a[np.arange(len(p)), name[p]] += 1
        b[np.arange(len(q)), name[q]] += 1
    return a.argmax(1), b.argmax(1)


def second_round(Ztr, Zte, seed):
    """Votes of all maps and the training rows in units of the scatter inside the groups."""
    S, T = votes(Ztr, Zte, seed)
    a, _ = cut(*space(S, T), seed)
    A, w = units(Ztr, merge(Ztr, a)[a])
    Ytr, Yte = Ztr @ A, Zte @ A
    for scale in (1.0, w):
        s, t = votes(Ytr * scale, Yte * scale, seed, maps=10)
        S, T = S + s, T + t
    return S, T, Ytr, Yte


def cluster(Ztr, Zte, seed):
    S, T, Y, _ = second_round(np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2), seed)
    return agree(*many_cuts(*space(S, T), Y, seed))

```

```
mean 0.9523, best so far 0.9488 on the same seeds: +0.0035 (standard error 0.0013; children better / worse: 15 / 4)
  rqa       0.9282  (+0.0046)
  autocorr  0.9763  (+0.0023)
time 136.0 s. Score calls left: 2.
```

## Summary

```
Built: cut and merge are repeated 28 times on the same votes, with 16 to 40 small groups and 3 starts of k-means each; the run that agrees best with all others names the groups, then the majority decides for training rows and new rows. Score: mean 0.952 against 0.949 (+0.0035, standard error 0.0013), rqa +0.005, autocorr +0.002; on three seeds that the scorer does not use +0.001. So the gain is small. Reason (tested): the best method already finds a group for all 7 tasks in every fold, so there are no wrong merges left to outvote. A single cut with few starts is 0.008 worse than the majority, but the best method used 10 starts. The rows that are still wrong in rqa are wrong in nearly all cuts (86 rows in more than 80% of the cuts), mostly bench jumps placed with shuttle run and cone shuffle run: 31 bench jumps go to shuttle run, only 4 the other way. With labels, one common scatter gets rqa 0.946, half own and half common scatter 0.959 (autocorr 0.975 and 0.983), so the groups differ in how wide they are: bench jumping is wide, shuttle run is narrow, and the border between them lies too far on the side of bench jumping.
```

