# Replay the groups into a linear discriminant

The current method stays the fast first system and gives the training rows their groups. Then a slow second system learns them by replay: from the current groups compute the means m_g, the shares p_g and the pooled covariance P inside the groups (add 10% of its mean diagonal to the diagonal), and give every training row x the group with the highest score m_g' inv(P) x - 0.5 * m_g' inv(P) m_g + log(p_g). Repeat this with the new groups up to 20 times or until no row changes; a group that would fall under 10 rows keeps its old mean. The new segments get their group from the final scores and no longer from the nearest centre in the vote space.

Why: In rqa a linear rule with labels reaches 0.94 and the maps reach 0.80, so the borders between the tasks are weighted sums of correlated features, which a Manhattan distance to prototypes cannot see. The rough groups are mostly right, so a rule with one common covariance learned from them can correct the segments near the borders, also the shuttle runs and bench jumps that are mixed up in autocorr.

## run_python rounds, ridge, hard or soft groups for the replay, on five seeds that the scorer does not use

```python
"""Replay: how many rounds, how much ridge, hard or soft groups? Seeds that the scorer does not use."""
import os
import time

import numpy as np
from movement_lab import folds, hits, load, name_groups, standardize
import idea

HERE = os.path.dirname(os.path.abspath(__file__))
PLACES = (HERE, "/home/claude/desks/opus/idea_105")
SEEDS = (11, 12, 13, 14, 15)


def get_votes(s, seed, i, A, B):
    for p in PLACES:
        f = os.path.join(p, f"votes_{s}_{seed}_{i}.npz")
        if os.path.exists(f):
            with np.load(f) as q:
                return q["S"].astype(float), q["T"].astype(float), 1
    S, T = idea.votes(A, B, seed)
    np.savez(os.path.join(HERE, f"votes_{s}_{seed}_{i}.npz"), S=S.astype(np.float32), T=T.astype(np.float32))
    return S, T, 0


def soft(Z, lab, rounds=50, ridge=0.1):
    """the same rule with shares of a row in every group (EM)"""
    R = np.eye(7)[lab]
    for _ in range(rounds):
        n = np.maximum(R.sum(0), 1e-9)
        m = R.T @ Z / n[:, None]
        P = (Z.T @ Z - (m * n[:, None]).T @ m) / (len(Z) - 7)
        P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
        w = np.linalg.solve(P, m.T)
        c = np.log(n / len(Z)) - 0.5 * (m.T * w).sum(0)
        L = Z @ w + c
        L = np.exp(L - L.max(1, keepdims=True))
        new = L / L.sum(1, keepdims=True)
        if np.abs(new - R).max() < 1e-4:
            break
        R = new
    return R.argmax(1), w, c


if __name__ == "__main__":
    t0, res, cached, wrong = time.time(), {}, 0, {}
    for seed in SEEDS:
        for s in ("rqa", "autocorr"):
            X, y, child = load(s)
            for i, te in enumerate(folds(child, seed)):
                if time.time() - t0 > 105:
                    continue
                tr = np.setdiff1d(np.arange(len(y)), te)
                A, B = standardize(X[tr], X[te])
                A, B = np.clip(A, -2, 2), np.clip(B, -2, 2)
                S, T, c = get_votes(s, seed, i, A, B)
                cached += c
                a, b = idea.cut(S, T, seed)
                f = idea.merge(A, a)
                first = f[a]

                def note(name, lab, place):
                    res.setdefault((s, name), []).append(hits(lab, place, y[tr], y[te]).mean())
                note("now", first, f[b])
                for ridge in (0.03, 0.1, 0.3):
                    w, c0, _ = idea.rule(A, first, ridge=ridge)
                    note(f"rule only, ridge {ridge}", first, (B @ w + c0).argmax(1))
                    for rounds in (1, 3, 20):
                        lab, w, c0 = idea.replay(A, first, rounds, ridge)
                        note(f"replay {rounds}, ridge {ridge}", lab, (B @ w + c0).argmax(1))
                    lab, w, c0 = soft(A, first, ridge=ridge)
                    note(f"soft, ridge {ridge}", lab, (B @ w + c0).argmax(1))
                lab, w, c0 = idea.replay(A, first)
                p = name_groups(lab, y[tr])[(B @ w + c0).argmax(1)]
                np.add.at(wrong.setdefault(s, np.zeros((8, 8), int)), (y[te], p), 1)
    print("folds", len(res["rqa", "now"]), len(res["autocorr", "now"]), "votes from file", cached, "seconds", round(time.time() - t0, 1))
    for name in [k[1] for k in res if k[0] == "rqa"]:
        line = name.ljust(22)
        for s in ("rqa", "autocorr"):
            v, now = np.array(res[s, name]), np.array(res[s, "now"])
            line += f"  {s} {v.mean():.4f} ({(v - now).mean():+.4f} +-{(v - now).std(ddof=1) / np.sqrt(len(v)):.4f})"
        print(line)
    for s in wrong:
        print(s, "task in rows, given name in columns\n", wrong[s][1:, 1:])

```

```
script: scripts/step01.py
exit code: 0   time: 23.49 s
--- stdout ---
folds 45 45 votes from file 54 seconds 23.4
now                     rqa 0.8880 (+0.0000 +-0.0000)  autocorr 0.9574 (+0.0000 +-0.0000)
rule only, ridge 0.03   rqa 0.9153 (+0.0273 +-0.0043)  autocorr 0.9764 (+0.0190 +-0.0036)
replay 1, ridge 0.03    rqa 0.9153 (+0.0273 +-0.0043)  autocorr 0.9764 (+0.0190 +-0.0036)
replay 3, ridge 0.03    rqa 0.9236 (+0.0356 +-0.0048)  autocorr 0.9708 (+0.0134 +-0.0038)
replay 20, ridge 0.03   rqa 0.9273 (+0.0394 +-0.0050)  autocorr 0.9704 (+0.0130 +-0.0038)
soft, ridge 0.03        rqa 0.9324 (+0.0444 +-0.0054)  autocorr 0.9602 (+0.0028 +-0.0040)
rule only, ridge 0.1    rqa 0.9130 (+0.0250 +-0.0045)  autocorr 0.9741 (+0.0167 +-0.0034)
replay 1, ridge 0.1     rqa 0.9130 (+0.0250 +-0.0045)  autocorr 0.9741 (+0.0167 +-0.0034)
replay 3, ridge 0.1     rqa 0.9241 (+0.0361 +-0.0051)  autocorr 0.9676 (+0.0102 +-0.0040)
replay 20, ridge 0.1    rqa 0.9245 (+0.0366 +-0.0050)  autocorr 0.9620 (+0.0046 +-0.0040)
soft, ridge 0.1         rqa 0.9329 (+0.0449 +-0.0056)  autocorr 0.9528 (-0.0046 +-0.0045)
rule only, ridge 0.3    rqa 0.9111 (+0.0231 +-0.0043)  autocorr 0.9741 (+0.0167 +-0.0033)
replay 1, ridge 0.3     rqa 0.9111 (+0.0231 +-0.0043)  autocorr 0.9741 (+0.0167 +-0.0033)
replay 3, ridge 0.3     rqa 0.9176 (+0.0296 +-0.0048)  autocorr 0.9681 (+0.0106 +-0.0042)
replay 20, ridge 0.3    rqa 0.9194 (+0.0315 +-0.0051)  autocorr 0.9630 (+0.0056 +-0.0044)
soft, ridge 0.3         rqa 0.9231 (+0.0352 +-0.0053)  autocorr 0.9537 (-0.0037 +-0.0045)
rqa task in rows, given name in columns
 [[264   0   5   1   0   0   0]
 [  0 517   5   0   0  18   0]
 [ 10   2 239  19   0   0   0]
 [  0   0   0 270   0   0   0]
 [  0   0   0   0 270   0   0]
 [  0   0   0  15   0 255   0]
 [ 33   0  45  10   0   0 182]]
autocorr task in rows, given name in columns
 [[256   0   5   0   0   0   9]
 [  0 530   5   0   5   0   0]
 [  5   0 260   5   0   0   0]
 [  0   0   5 265   0   0   0]
 [  0   0   0   0 270   0   0]
 [  0   0   0  43   0 227   0]
 [  0   0   0   0   0   0 270]]

```

## run_python smaller ridge for the replay, and the ceiling of the same rule with labels

```python
"""Smaller ridge for the replay; the same rule taught with the true labels as the ceiling."""
import time

import numpy as np
from movement_lab import folds, hits, load, standardize
import idea
from test1 import get_votes

SEEDS = (11, 12, 13, 14, 15)
t0, res = time.time(), {}
for seed in SEEDS:
    for s in ("rqa", "autocorr"):
        X, y, child = load(s)
        for i, te in enumerate(folds(child, seed)):
            tr = np.setdiff1d(np.arange(len(y)), te)
            A0, B0 = standardize(X[tr], X[te])
            A, B = np.clip(A0, -2, 2), np.clip(B0, -2, 2)
            S, T, _ = get_votes(s, seed, i, A, B)
            a, b = idea.cut(S, T, seed)
            f = idea.merge(A, a)
            first = f[a]

            def note(name, lab, place):
                res.setdefault((s, name), []).append(hits(lab, place, y[tr], y[te]).mean())
            note("now", first, f[b])
            for ridge in (0.001, 0.003, 0.01, 0.03, 0.06):
                for rounds in (1, 3, 20):
                    lab, w, c0 = idea.replay(A, first, rounds, ridge)
                    note(f"replay {rounds}, ridge {ridge}", lab, (B @ w + c0).argmax(1))
            lab, w, c0 = idea.replay(A0, first, 20, 0.03)
            note("not clipped, 0.03", lab, (B0 @ w + c0).argmax(1))
            for ridge in (0.003, 0.03):
                w, c0, _ = idea.rule(A, y[tr] - 1, ridge=ridge)
                note(f"with labels, {ridge}", y[tr] - 1, (B @ w + c0).argmax(1))
print("seconds", round(time.time() - t0, 1))
for name in [k[1] for k in res if k[0] == "rqa"]:
    line, both = name.ljust(24), []
    for s in ("rqa", "autocorr"):
        v, now = np.array(res[s, name]), np.array(res[s, "now"])
        both.append(v.mean())
        line += f"  {s} {v.mean():.4f} ({(v - now).mean():+.4f} +-{(v - now).std(ddof=1) / np.sqrt(len(v)):.4f})"
    print(line, f"  mean {np.mean(both):.4f}")

```

```
script: scripts/step02.py
exit code: 1   time: 0.2 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "/home/claude/desks/opus/idea_106/scripts/step02.py", line 33, in <module>
    w, c0, _ = idea.rule(A, y[tr] - 1, ridge=ridge)
               ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/claude/desks/opus/idea_106/idea.py", line 67, in rule
    P = E.T @ E / (len(Z) - G)
                   ~~~~~~~^~~
OverflowError: Python integer 384 out of bounds for int8

```

## run_python smaller ridge for the replay, and the ceiling of the same rule with labels (fixed integer type)

```python
"""Smaller ridge for the replay; the same rule taught with the true labels as the ceiling."""
import time

import numpy as np
from movement_lab import folds, hits, load, standardize
import idea
from test1 import get_votes

SEEDS = (11, 12, 13, 14, 15)
t0, res = time.time(), {}
for seed in SEEDS:
    for s in ("rqa", "autocorr"):
        X, y, child = load(s)
        for i, te in enumerate(folds(child, seed)):
            tr = np.setdiff1d(np.arange(len(y)), te)
            A0, B0 = standardize(X[tr], X[te])
            A, B = np.clip(A0, -2, 2), np.clip(B0, -2, 2)
            S, T, _ = get_votes(s, seed, i, A, B)
            a, b = idea.cut(S, T, seed)
            f = idea.merge(A, a)
            first = f[a]

            def note(name, lab, place):
                res.setdefault((s, name), []).append(hits(lab, place, y[tr], y[te]).mean())
            note("now", first, f[b])
            for ridge in (0.001, 0.003, 0.01, 0.03, 0.06):
                for rounds in (1, 3, 20):
                    lab, w, c0 = idea.replay(A, first, rounds, ridge)
                    note(f"replay {rounds}, ridge {ridge}", lab, (B @ w + c0).argmax(1))
            lab, w, c0 = idea.replay(A0, first, 20, 0.03)
            note("not clipped, 0.03", lab, (B0 @ w + c0).argmax(1))
            for ridge in (0.003, 0.03):
                w, c0, _ = idea.rule(A, y[tr].astype(int) - 1, ridge=ridge)
                note(f"with labels, {ridge}", y[tr] - 1, (B @ w + c0).argmax(1))
print("seconds", round(time.time() - t0, 1))
for name in [k[1] for k in res if k[0] == "rqa"]:
    line, both = name.ljust(24), []
    for s in ("rqa", "autocorr"):
        v, now = np.array(res[s, name]), np.array(res[s, "now"])
        both.append(v.mean())
        line += f"  {s} {v.mean():.4f} ({(v - now).mean():+.4f} +-{(v - now).std(ddof=1) / np.sqrt(len(v)):.4f})"
    print(line, f"  mean {np.mean(both):.4f}")

```

```
script: scripts/step03.py
exit code: 0   time: 9.02 s
--- stdout ---
seconds 8.9
now                       rqa 0.8880 (+0.0000 +-0.0000)  autocorr 0.9574 (+0.0000 +-0.0000)   mean 0.9227
replay 1, ridge 0.001     rqa 0.9185 (+0.0306 +-0.0044)  autocorr 0.9773 (+0.0199 +-0.0036)   mean 0.9479
replay 3, ridge 0.001     rqa 0.9245 (+0.0366 +-0.0044)  autocorr 0.9750 (+0.0176 +-0.0037)   mean 0.9498
replay 20, ridge 0.001    rqa 0.9269 (+0.0389 +-0.0045)  autocorr 0.9750 (+0.0176 +-0.0037)   mean 0.9509
replay 1, ridge 0.003     rqa 0.9194 (+0.0315 +-0.0044)  autocorr 0.9769 (+0.0194 +-0.0036)   mean 0.9481
replay 3, ridge 0.003     rqa 0.9231 (+0.0352 +-0.0045)  autocorr 0.9741 (+0.0167 +-0.0038)   mean 0.9486
replay 20, ridge 0.003    rqa 0.9245 (+0.0366 +-0.0048)  autocorr 0.9741 (+0.0167 +-0.0038)   mean 0.9493
replay 1, ridge 0.01      rqa 0.9162 (+0.0282 +-0.0045)  autocorr 0.9769 (+0.0194 +-0.0037)   mean 0.9465
replay 3, ridge 0.01      rqa 0.9227 (+0.0347 +-0.0048)  autocorr 0.9741 (+0.0167 +-0.0038)   mean 0.9484
replay 20, ridge 0.01     rqa 0.9245 (+0.0366 +-0.0046)  autocorr 0.9722 (+0.0148 +-0.0038)   mean 0.9484
replay 1, ridge 0.03      rqa 0.9153 (+0.0273 +-0.0043)  autocorr 0.9764 (+0.0190 +-0.0036)   mean 0.9458
replay 3, ridge 0.03      rqa 0.9236 (+0.0356 +-0.0048)  autocorr 0.9708 (+0.0134 +-0.0038)   mean 0.9472
replay 20, ridge 0.03     rqa 0.9273 (+0.0394 +-0.0050)  autocorr 0.9704 (+0.0130 +-0.0038)   mean 0.9488
replay 1, ridge 0.06      rqa 0.9139 (+0.0259 +-0.0043)  autocorr 0.9750 (+0.0176 +-0.0034)   mean 0.9444
replay 3, ridge 0.06      rqa 0.9259 (+0.0380 +-0.0051)  autocorr 0.9694 (+0.0120 +-0.0039)   mean 0.9477
replay 20, ridge 0.06     rqa 0.9273 (+0.0394 +-0.0052)  autocorr 0.9681 (+0.0106 +-0.0038)   mean 0.9477
not clipped, 0.03         rqa 0.9208 (+0.0329 +-0.0047)  autocorr 0.9736 (+0.0162 +-0.0036)   mean 0.9472
with labels, 0.003        rqa 0.9509 (+0.0630 +-0.0072)  autocorr 0.9773 (+0.0199 +-0.0036)   mean 0.9641
with labels, 0.03         rqa 0.9463 (+0.0583 +-0.0069)  autocorr 0.9759 (+0.0185 +-0.0037)   mean 0.9611

```

## score linear discriminant taught by the merged groups, up to 20 rounds of replay, ridge 1% of the mean diagonal

```python
"""The groups of the maps are replayed into a linear discriminant.

First system (as before): 20 short maps vote, 28 small groups are cut out of the votes and
merged to seven. Second system (new): a linear rule with one common covariance learns these
groups, gives every training row the group with the best score, learns again from the new
groups, and so on until nothing changes. New rows are placed by this rule."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20


def votes(Ztr, Zte, seed, maps=20, size=7, passes=200):
    """S: how much the maps link two training rows, T: a new row and a training row."""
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


def rule(Z, lab, m=None, ridge=0.01, smallest=10):
    """Linear discriminant learned from the groups: (weights, constants, means)."""
    G = lab.max() + 1 if m is None else len(m)
    n = np.bincount(lab, minlength=G)
    new = np.stack([Z[lab == g].mean(0) if n[g] >= smallest or m is None else m[g] for g in range(G)])
    E = Z - new[lab]
    P = E.T @ E / (len(Z) - G)
    P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
    w = np.linalg.solve(P, new.T)
    return w, np.log(np.maximum(n, 1) / len(Z)) - 0.5 * (new.T * w).sum(0), new


def replay(Z, lab, rounds=20, ridge=0.01):
    """The rule teaches itself: groups -> rule -> groups, until nothing changes."""
    m = None
    for _ in range(rounds):
        w, c, m = rule(Z, lab, m, ridge)
        new = (Z @ w + c).argmax(1)
        if np.array_equal(new, lab):
            break
        lab = new
    return lab, w, c


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    a, _ = cut(*votes(Ztr, Zte, seed), seed)
    lab, w, c = replay(Ztr, merge(Ztr, a)[a])
    return lab, (Zte @ w + c).argmax(1)

```

```
mean 0.9520, best so far 0.9280 on the same seeds: +0.0240 (standard error 0.0058; children better / worse: 31 / 8)
  rqa       0.9317  (+0.0370)
  autocorr  0.9722  (+0.0110)
time 33.8 s. Score calls left: 2.
```

## Summary

```
Built: the merged groups of the training rows teach a linear discriminant with one common covariance; it regroups the training rows and learns again, up to 20 rounds or until nothing changes, and it alone places the new rows. The ridge is 1% of the mean diagonal instead of 10%: between 0.1% and 3% the result is the same (0.948 to 0.951 on five seeds that the scorer does not use), 10% and more is a little worse in autocorr. Score: mean 0.952 against 0.928, rqa +0.037, autocorr +0.011. Reason (tested): the borders between the tasks are weighted sums of correlated features. The rule without any replay already gives most of the gain (rqa +0.028, autocorr +0.019), the rounds of replay add about 0.01 in rqa and take a little away in autocorr. The same rule taught with the true labels gets rqa 0.951 and autocorr 0.977, so the room that is left is about 0.02 in rqa. What is still wrong: a third of the bench jumps in rqa (they go to cone shuffle run and shuttle run), and in autocorr some hoops passings that go to ring collection run.
```

