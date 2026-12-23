# Second round of maps in fluctuation units

Run the current method as it is, but stop merging at 12 groups. Compute P, the pooled covariance of the 27 clipped features inside these 12 groups (plus 1% of its mean diagonal on the diagonal), and T, the covariance of all training rows, and find the directions v_j and ratios r_j with T v = r P v, scaled so that v'Pv = 1. Every training row and every new row z gets the new coordinates y_j = sqrt(max(0, 1 - 1/r_j)) * v_j'z, so each direction is measured in units of its own fluctuation and directions that only fluctuate disappear. Then train the 20 maps a second time, on y instead of z, and do votes, cut and merge to 7 on y exactly as now; the groups of this second round are the result for training rows and new rows.

Why: In rqa the inner variance of a task is up to 6 in its longest direction and far below 1 in most others, and cone shuffle run and bench jumping differ by small steps across that direction, which a Manhattan distance in the raw features drowns. In units of the fluctuation the clouds become round, so the same maps can separate and place them; where the tasks are already far apart (the other sets) the votes stay as clear as they are.

## run_python second round of maps: units from 7, 12 or 28 groups, with or without weights, two seeds that the scorer does not use

```python
"""Second round of maps: from how many groups should the units come, with or without weights?"""
import os
import time

import numpy as np
from movement_lab import folds, hits, load, name_groups, standardize
import idea

HERE = os.path.dirname(os.path.abspath(__file__))
PLACES = [HERE] + [f"/home/claude/desks/opus/idea_{n}{d}" for n in (105, 106, 107) for d in ("", "/scripts")]


def get_votes(s, seed, i, A, B):
    for p in PLACES:
        f = os.path.join(p, f"votes_{s}_{seed}_{i}.npz")
        if os.path.exists(f):
            with np.load(f) as q:
                return q["S"].astype(float), q["T"].astype(float), 1
    S, T = idea.votes(A, B, seed)
    np.savez(os.path.join(HERE, f"votes_{s}_{seed}_{i}.npz"), S=S.astype(np.float32), T=T.astype(np.float32))
    return S, T, 0


def table(res, sets, base="now"):
    for name in [k[1] for k in res if k[0] == sets[0]]:
        line = name.ljust(20)
        for s in sets:
            v, now = np.array(res[s, name]), np.array(res[s, base])
            line += f" {s} {v.mean():.4f} ({(v - now).mean():+.4f} +-{(v - now).std(ddof=1) / np.sqrt(len(v)):.4f})"
        print(line)


if __name__ == "__main__":
    t0, res, cached = time.time(), {}, 0
    VARIANTS = {"12 groups": (12, True), "28 groups": (28, True), "7 groups": (7, True), "12, no weights": (12, False)}
    for seed in (11, 12):
        for s in ("rqa", "autocorr"):
            X, y, child = load(s)
            for i, te in enumerate(folds(child, seed)):
                if time.time() - t0 > 108:
                    continue
                tr = np.setdiff1d(np.arange(len(y)), te)
                A, B = standardize(X[tr], X[te])
                A, B = np.clip(A, -2, 2), np.clip(B, -2, 2)
                S, T, c = get_votes(s, seed, i, A, B)
                cached += c
                a, b = idea.cut(S, T, seed)
                f = idea.merge(A, a)
                res.setdefault((s, "now"), []).append(hits(f[a], f[b], y[tr], y[te]).mean())
                res.setdefault((s, "now, small"), []).append((name_groups(a, y[tr])[b] == y[te]).mean())
                for name, (stop, weighted) in VARIANTS.items():
                    M = idea.units(A, idea.merge(A, a, stop)[a] if stop < 28 else a, weighted=weighted)
                    P, Q = np.ascontiguousarray(A @ M), np.ascontiguousarray(B @ M)
                    p, q = idea.cut(*idea.votes(P, Q, seed), seed)
                    f = idea.merge(P, p)
                    res.setdefault((s, name), []).append(hits(f[p], f[q], y[tr], y[te]).mean())
                    res.setdefault((s, name + ", small"), []).append((name_groups(p, y[tr])[q] == y[te]).mean())
    print("folds", len(res["rqa", "now"]), len(res["autocorr", "now"]), "votes from file", cached, "seconds", round(time.time() - t0, 1))
    print("'small' = before merging, every small group named by its most frequent task")
    table(res, ("rqa", "autocorr"))

```

```
script: scripts/step01.py
exit code: 0   time: 69.65 s
--- stdout ---
folds 18 18 votes from file 36 seconds 69.5
'small' = before merging, every small group named by its most frequent task
now                  rqa 0.8981 (+0.0000 +-0.0000) autocorr 0.9537 (+0.0000 +-0.0000)
now, small           rqa 0.9132 (+0.0150 +-0.0044) autocorr 0.9537 (+0.0000 +-0.0000)
12 groups            rqa 0.8970 (-0.0012 +-0.0091) autocorr 0.9722 (+0.0185 +-0.0075)
12 groups, small     rqa 0.9109 (+0.0127 +-0.0091) autocorr 0.9757 (+0.0220 +-0.0066)
28 groups            rqa 0.9062 (+0.0081 +-0.0079) autocorr 0.9734 (+0.0197 +-0.0076)
28 groups, small     rqa 0.9190 (+0.0208 +-0.0089) autocorr 0.9769 (+0.0231 +-0.0065)
7 groups             rqa 0.9086 (+0.0104 +-0.0099) autocorr 0.9792 (+0.0255 +-0.0049)
7 groups, small      rqa 0.9051 (+0.0069 +-0.0079) autocorr 0.9792 (+0.0255 +-0.0046)
12, no weights       rqa 0.9259 (+0.0278 +-0.0081) autocorr 0.9606 (+0.0069 +-0.0051)
12, no weights, small rqa 0.9317 (+0.0336 +-0.0086) autocorr 0.9630 (+0.0093 +-0.0048)

```

## run_python do units of the inner scatter do harm in spectr, mix and tsfresh?

```python
"""Do the units of the inner scatter do harm in the three easy sets? Compared with the linear rule in the same units."""
import time

import numpy as np
from movement_lab import folds, hits, load, name_groups, standardize
import idea
from test1 import get_votes, table


def rule(Z, lab, ridge=0.01):
    n = np.bincount(lab)
    m = np.stack([Z[lab == g].mean(0) for g in range(len(n))])
    P = (Z - m[lab]).T @ (Z - m[lab]) / (len(Z) - len(m))
    w = np.linalg.solve(P + ridge * np.trace(P) / len(P) * np.eye(len(P)), m.T)
    return w, np.log(n / len(Z)) - 0.5 * (m.T * w).sum(0)


if __name__ == "__main__":
    t0, res = time.time(), {}
    sets = ("spectr", "mix", "tsfresh")
    for seed in (11, 12):
        for s in sets:
            X, y, child = load(s)
            for i, te in enumerate(folds(child, seed)):
                if time.time() - t0 > 108:
                    continue
                tr = np.setdiff1d(np.arange(len(y)), te)
                A, B = standardize(X[tr], X[te])
                A, B = np.clip(A, -2, 2), np.clip(B, -2, 2)
                S, T, _ = get_votes(s, seed, i, A, B)
                a, b = idea.cut(S, T, seed)
                f = idea.merge(A, a)

                def note(name, lab, place):
                    res.setdefault((s, name), []).append(hits(lab, place, y[tr], y[te]).mean())
                note("now", f[a], f[b])
                w, c = rule(A, f[a])
                note("linear rule", f[a], (B @ w + c).argmax(1))
                lab = f[a]
                for _ in range(20):
                    w, c = rule(A, lab)
                    new = (A @ w + c).argmax(1)
                    if np.array_equal(new, lab) or len(np.unique(new)) < 7:
                        break
                    lab = new
                note("rule, 20 rounds", lab, (B @ w + c).argmax(1))
                for name, (stop, weighted) in {"7, weights": (7, True), "12, no weights": (12, False)}.items():
                    M = idea.units(A, idea.merge(A, a, stop)[a], weighted=weighted)
                    P, Q = np.ascontiguousarray(A @ M), np.ascontiguousarray(B @ M)
                    p, q = idea.cut(*idea.votes(P, Q, seed), seed)
                    f = idea.merge(P, p)
                    note(name, f[p], f[q])
    print("folds", [len(res[s, "now"]) for s in sets], "seconds", round(time.time() - t0, 1))
    table(res, sets)
    print("worst folds:", {n: [round(float(min(res[s, n])), 2) for s in sets] for n in ("now", "linear rule", "rule, 20 rounds", "7, weights", "12, no weights")})

```

```
script: scripts/step02.py
exit code: 0   time: 74.22 s
--- stdout ---
folds [18, 18, 18] seconds 74.1
now                  spectr 0.9942 (+0.0000 +-0.0000) mix 0.9861 (+0.0000 +-0.0000) tsfresh 0.9954 (+0.0000 +-0.0000)
linear rule          spectr 0.9907 (-0.0035 +-0.0019) mix 0.9884 (+0.0023 +-0.0050) tsfresh 0.9919 (-0.0035 +-0.0035)
rule, 20 rounds      spectr 0.9896 (-0.0046 +-0.0027) mix 0.9884 (+0.0023 +-0.0053) tsfresh 0.9907 (-0.0046 +-0.0036)
7, weights           spectr 0.9965 (+0.0023 +-0.0023) mix 0.9884 (+0.0023 +-0.0047) tsfresh 0.9965 (+0.0012 +-0.0026)
12, no weights       spectr 0.9931 (-0.0012 +-0.0039) mix 0.9838 (-0.0023 +-0.0050) tsfresh 0.9919 (-0.0035 +-0.0035)
worst folds: {'now': [0.96, 0.94, 0.98], 'linear rule': [0.96, 0.96, 0.96], 'rule, 20 rounds': [0.96, 0.96, 0.96], '7, weights': [0.98, 0.96, 0.98], '12, no weights': [0.94, 0.92, 0.96]}

```

## run_python units from 7 groups, with a floor for the weight of directions without group differences, two other seeds

```python
"""Units from 7 groups: how much weight may directions keep in which the 7 groups do not differ?"""
import time

import numpy as np
from movement_lab import folds, hits, load, name_groups, standardize
import idea
from test1 import get_votes, table

if __name__ == "__main__":
    t0, res = time.time(), {}
    for seed in (13, 14):
        for s in ("rqa", "autocorr"):
            X, y, child = load(s)
            for i, te in enumerate(folds(child, seed)):
                if time.time() - t0 > 110:
                    continue
                tr = np.setdiff1d(np.arange(len(y)), te)
                A, B = standardize(X[tr], X[te])
                A, B = np.clip(A, -2, 2), np.clip(B, -2, 2)
                S, T, _ = get_votes(s, seed, i, A, B)
                a, b = idea.cut(S, T, seed)
                f = idea.merge(A, a)
                res.setdefault((s, "now"), []).append(hits(f[a], f[b], y[tr], y[te]).mean())
                M = idea.units(A, f[a], weighted=False)
                r = np.var(A @ M, axis=0, ddof=1)                     # total scatter in units of the inner one
                share = np.maximum(0, 1 - 1 / r)
                for floor in (0.0, 0.1, 0.3, 1.0):
                    w = np.sqrt(floor + (1 - floor) * share)
                    P, Q = np.ascontiguousarray(A @ M * w), np.ascontiguousarray(B @ M * w)
                    p, q = idea.cut(*idea.votes(P, Q, seed), seed)
                    g = idea.merge(P, p)
                    res.setdefault((s, f"floor {floor}"), []).append(hits(g[p], g[q], y[tr], y[te]).mean())
                    res.setdefault((s, f"floor {floor}, small"), []).append((name_groups(p, y[tr])[q] == y[te]).mean())
    print("folds", len(res["rqa", "now"]), len(res["autocorr", "now"]), "seconds", round(time.time() - t0, 1))
    table(res, ("rqa", "autocorr"))

```

```
script: scripts/step03.py
exit code: 0   time: 69.86 s
--- stdout ---
folds 18 18 seconds 69.8
now                  rqa 0.8762 (+0.0000 +-0.0000) autocorr 0.9583 (+0.0000 +-0.0000)
floor 0.0            rqa 0.8866 (+0.0104 +-0.0085) autocorr 0.9734 (+0.0150 +-0.0055)
floor 0.0, small     rqa 0.8970 (+0.0208 +-0.0086) autocorr 0.9745 (+0.0162 +-0.0055)
floor 0.1            rqa 0.9062 (+0.0301 +-0.0072) autocorr 0.9653 (+0.0069 +-0.0069)
floor 0.1, small     rqa 0.9120 (+0.0359 +-0.0092) autocorr 0.9745 (+0.0162 +-0.0040)
floor 0.3            rqa 0.8993 (+0.0231 +-0.0114) autocorr 0.9630 (+0.0046 +-0.0057)
floor 0.3, small     rqa 0.9178 (+0.0417 +-0.0114) autocorr 0.9688 (+0.0104 +-0.0042)
floor 1.0            rqa 0.9201 (+0.0440 +-0.0108) autocorr 0.9688 (+0.0104 +-0.0045)
floor 1.0, small     rqa 0.9213 (+0.0451 +-0.0117) autocorr 0.9711 (+0.0127 +-0.0048)

```

## run_python a third round and more ridge, units from 7 groups without weights, two other seeds

```python
"""Units from 7 groups without weights: is a third round better, and how much ridge?"""
import time

import numpy as np
from movement_lab import folds, hits, load, name_groups, standardize
import idea
from test1 import get_votes, table

if __name__ == "__main__":
    t0, res = time.time(), {}
    for seed in (15, 16):
        for s in ("rqa", "autocorr"):
            X, y, child = load(s)
            for i, te in enumerate(folds(child, seed)):
                if time.time() - t0 > 112:
                    continue
                tr = np.setdiff1d(np.arange(len(y)), te)
                A, B = standardize(X[tr], X[te])
                A, B = np.clip(A, -2, 2), np.clip(B, -2, 2)
                S, T, _ = get_votes(s, seed, i, A, B)
                a, b = idea.cut(S, T, seed)
                f = idea.merge(A, a)
                res.setdefault((s, "now"), []).append(hits(f[a], f[b], y[tr], y[te]).mean())
                for ridge in (0.01, 0.1):
                    lab = f[a]
                    for turn in (2, 3):
                        M = idea.units(A, lab, ridge, weighted=False)
                        P, Q = np.ascontiguousarray(A @ M), np.ascontiguousarray(B @ M)
                        p, q = idea.cut(*idea.votes(P, Q, seed), seed)
                        g = idea.merge(P, p)
                        lab = g[p]
                        res.setdefault((s, f"round {turn}, ridge {ridge}"), []).append(hits(g[p], g[q], y[tr], y[te]).mean())
                        res.setdefault((s, f"  small"), []).append((name_groups(p, y[tr])[q] == y[te]).mean()) if ridge == 0.01 and turn == 2 else None
    print("folds", len(res["rqa", "now"]), len(res["autocorr", "now"]), "seconds", round(time.time() - t0, 1))
    table(res, ("rqa", "autocorr"))

```

```
script: scripts/step04.py
exit code: 0   time: 76.3 s
--- stdout ---
folds 18 18 seconds 76.2
now                  rqa 0.8947 (+0.0000 +-0.0000) autocorr 0.9606 (+0.0000 +-0.0000)
round 2, ridge 0.01  rqa 0.9120 (+0.0174 +-0.0103) autocorr 0.9711 (+0.0104 +-0.0054)
  small              rqa 0.9144 (+0.0197 +-0.0091) autocorr 0.9734 (+0.0127 +-0.0045)
round 3, ridge 0.01  rqa 0.9201 (+0.0255 +-0.0092) autocorr 0.9664 (+0.0058 +-0.0067)
round 2, ridge 0.1   rqa 0.9074 (+0.0127 +-0.0116) autocorr 0.9688 (+0.0081 +-0.0054)
round 3, ridge 0.1   rqa 0.9190 (+0.0243 +-0.0101) autocorr 0.9641 (+0.0035 +-0.0070)

```

## run_python maps of the second round with weights, without, or half of each; all five sets

```python
"""Units from 7 groups. Which maps should vote in the second round: with weights, without, or both? All five sets."""
import time

import numpy as np
from movement_lab import SETS, folds, hits, load, standardize
import idea
from test1 import get_votes

if __name__ == "__main__":
    t0, res = time.time(), {}
    for seed in (11, 12):
        for s in SETS:
            X, y, child = load(s)
            for i, te in enumerate(folds(child, seed)):
                if time.time() - t0 > 112:
                    continue
                tr = np.setdiff1d(np.arange(len(y)), te)
                A, B = standardize(X[tr], X[te])
                A, B = np.clip(A, -2, 2), np.clip(B, -2, 2)
                S, T, _ = get_votes(s, seed, i, A, B)
                a, b = idea.cut(S, T, seed)
                f = idea.merge(A, a)
                res.setdefault((s, "now"), []).append(hits(f[a], f[b], y[tr], y[te]).mean())
                N = idea.units(A, f[a], weighted=False)
                W = idea.units(A, f[a], weighted=True)
                PN, QN = np.ascontiguousarray(A @ N), np.ascontiguousarray(B @ N)
                SN, TN = idea.votes(PN, QN, seed, maps=10)
                SW, TW = idea.votes(np.ascontiguousarray(A @ W), np.ascontiguousarray(B @ W), seed, maps=10)
                for name, (S2, T2) in {"10 without": (SN, TN), "10 with": (SW, TW), "10 + 10": (SN + SW, TN + TW),
                                       "10 + 10 + first": (SN + SW + S, TN + TW + T)}.items():
                    p, q = idea.cut(S2, T2, seed)
                    g = idea.merge(PN, p)
                    res.setdefault((s, name), []).append(hits(g[p], g[q], y[tr], y[te]).mean())
    print("folds", [len(res[s, "now"]) for s in SETS], "seconds", round(time.time() - t0, 1))
    now = np.concatenate([res[s, "now"] for s in SETS])
    for name in ("now", "10 without", "10 with", "10 + 10", "10 + 10 + first"):
        v = np.concatenate([res[s, name] for s in SETS])
        print(name.ljust(16), " ".join(f"{s} {np.mean(res[s, name]):.4f} ({np.mean(res[s, name]) - np.mean(res[s, 'now']):+.4f})" for s in SETS),
              f" mean {v.mean():.4f} ({(v - now).mean():+.4f} +-{(v - now).std(ddof=1) / np.sqrt(len(v)):.4f})")

```

```
script: scripts/step05.py
exit code: 0   time: 79.67 s
--- stdout ---
folds [18, 18, 18, 18, 18] seconds 79.6
now              rqa 0.8981 (+0.0000) autocorr 0.9537 (+0.0000) spectr 0.9942 (+0.0000) mix 0.9861 (+0.0000) tsfresh 0.9954 (+0.0000)  mean 0.9655 (+0.0000 +-0.0000)
10 without       rqa 0.9097 (+0.0116) autocorr 0.9606 (+0.0069) spectr 0.9942 (+0.0000) mix 0.9896 (+0.0035) tsfresh 0.9884 (-0.0069)  mean 0.9685 (+0.0030 +-0.0022)
10 with          rqa 0.9051 (+0.0069) autocorr 0.9745 (+0.0208) spectr 0.9954 (+0.0012) mix 0.9884 (+0.0023) tsfresh 0.9942 (-0.0012)  mean 0.9715 (+0.0060 +-0.0025)
10 + 10          rqa 0.9132 (+0.0150) autocorr 0.9757 (+0.0220) spectr 0.9954 (+0.0012) mix 0.9896 (+0.0035) tsfresh 0.9919 (-0.0035)  mean 0.9731 (+0.0076 +-0.0026)
10 + 10 + first  rqa 0.9190 (+0.0208) autocorr 0.9769 (+0.0231) spectr 0.9954 (+0.0012) mix 0.9884 (+0.0023) tsfresh 0.9965 (+0.0012)  mean 0.9752 (+0.0097 +-0.0022)

```

## score second round of 20 maps in units of the scatter inside the 7 groups (10 with, 10 without direction weights), votes added to those of the first round

```python
"""Two rounds of maps: the second one works in units of the fluctuation inside the groups.

Round one is the method as it was: 20 short maps vote, 28 small groups are cut out of the
votes and merged to seven. The scatter inside these groups gives the units for round two:
every direction is divided by its own fluctuation. Ten more maps see all directions in these
units, ten more see only the directions in which the groups differ. The votes of the three
kinds of maps count the same; they are cut and merged as before."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20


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


def cut(S, T, seed, k=SMALL, vectors=VECTORS):
    """k groups of the training rows by spectral clustering, new rows go to the nearest centre."""
    w, U, d = top_vectors(S, vectors)
    lab, centres = kmeans(unit_rows(U), k, seed, starts=10)
    used = np.unique(lab)                                             # no empty groups
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = votes(Ztr, Zte, seed)
    a, _ = cut(S, T, seed)
    A, w = units(Ztr, merge(Ztr, a)[a])
    Ytr, Yte = Ztr @ A, Zte @ A
    for scale in (1.0, w):
        s, t = votes(Ytr * scale, Yte * scale, seed, maps=10)
        S, T = S + s, T + t
    a, b = cut(S, T, seed)
    final = merge(Ytr, a)
    return final[a], final[b]

```

```
mean 0.9488, best so far 0.9280 on the same seeds: +0.0208 (standard error 0.0045; children better / worse: 31 / 6)
  rqa       0.9236  (+0.0289)
  autocorr  0.9740  (+0.0127)
time 68.6 s. Score calls left: 2.
```

## Summary

```
Built: round one is the method as it was. The scatter inside its 7 groups gives the units for 20 more maps: 10 see all directions, each divided by its own fluctuation, 10 see only the directions in which the groups differ (weight sqrt(1 - 1/r)). Their votes are added to those of the first round, then cut and merge as before. Changes against the text: units from 7 groups instead of 12, and both kinds of weights plus the first votes together. Tested on seeds that the scorer does not use: with weights only, autocorr gains (+0.02) and rqa little (+0.01), because the weights hide directions that round one missed; without weights rqa gains more (+0.02 to +0.04) but tsfresh loses a little (-0.007); all three votes together lose in no set (rqa +0.021, autocorr +0.023, spectr +0.001, mix +0.002, tsfresh +0.001). A third round changes nothing on average. Score: mean 0.949 against 0.928, rqa +0.029, autocorr +0.013. Reason: in units of the inner scatter the long clouds become round, so maps can separate tasks that differ by a small step across the cloud. That the three kinds of votes correct each other's errors is a guess.
```

