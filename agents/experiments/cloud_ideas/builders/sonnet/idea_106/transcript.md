# Replay the groups into a linear discriminant

The current method stays the fast first system and gives the training rows their groups. Then a slow second system learns them by replay: from the current groups compute the means m_g, the shares p_g and the pooled covariance P inside the groups (add 10% of its mean diagonal to the diagonal), and give every training row x the group with the highest score m_g' inv(P) x - 0.5 * m_g' inv(P) m_g + log(p_g). Repeat this with the new groups up to 20 times or until no row changes; a group that would fall under 10 rows keeps its old mean. The new segments get their group from the final scores and no longer from the nearest centre in the vote space.

Why: In rqa a linear rule with labels reaches 0.94 and the maps reach 0.80, so the borders between the tasks are weighted sums of correlated features, which a Manhattan distance to prototypes cannot see. The rough groups are mostly right, so a rule with one common covariance learned from them can correct the segments near the borders, also the shuttle runs and bench jumps that are mixed up in autocorr.

## run_python runtime, group sizes, rqa seed 1

```python
import sys, time
import numpy as np
sys.path.insert(0, "/home/claude/desks/sonnet_builds/idea_106")
import movement_lab as ml
import replay as r

X, y, child = ml.load("rqa")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = ml.standardize(X[tr], X[te])
g, h = r.cluster(A, B, 1)
print("groups", len(set(g)), np.bincount(g))
for k in range(7):
    print(k, np.bincount(y[tr][g == k], minlength=8)[1:])
t = time.time()
print(ml.score(r.cluster, sets=("rqa",), seeds=(1,)), "s", round(time.time() - t))

```

```
script: scripts/step01.py
exit code: 0   time: 4.66 s
--- stdout ---
groups 7 [91 49 54 56 48 39 47]
0 [ 0 91  0  0  0  0  0]
1 [ 0  1  0  0 48  0  0]
2 [47  0  1  0  0  0  6]
3 [ 0  0  5 48  0  3  0]
4 [ 0  3  0  0  0 45  0]
5 [ 1  0  0  0  0  0 38]
6 [ 0  1 42  0  0  0  4]
{'rqa': 0.9282407407407407, 'mean': 0.9282407407407407} s 4

```

## score current best plus LDA replay of the groups, test rows from the final discriminant scores

```python
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20


def votes(Ztr, Zte, seed, maps=20, size=7, passes=200):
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


def cut(S, seed, k=SMALL, vectors=VECTORS):
    w, U, d = top_vectors(S, vectors)
    lab = kmeans(unit_rows(U), k, seed, starts=10)[0]
    return np.unique(lab, return_inverse=True)[1]


def merge(Z, lab, k=GROUPS, ridge=0.1):
    G = lab.max() + 1
    member = [[g] for g in range(G)]
    n = np.bincount(lab).astype(float)
    m = np.stack([Z[lab == g].mean(0) for g in range(G)])
    inside = (Z - m[lab]).T @ (Z - m[lab])
    while len(n) > k:
        P = inside / (len(Z) - len(n))
        P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
        a, b = np.triu_indices(len(n), 1)
        e, h = m[a] - m[b], n[a] * n[b] / (n[a] + n[b])
        i = (h * (e @ np.linalg.inv(P) * e).sum(1)).argmin()
        a, b, e, h = a[i], b[i], e[i], h[i]
        inside = inside + h * np.outer(e, e)
        m[a], n[a] = (n[a] * m[a] + n[b] * m[b]) / (n[a] + n[b]), n[a] + n[b]
        m, n = np.delete(m, b, 0), np.delete(n, b)
        member[a] += member.pop(b)
    final = np.zeros(G, int)
    for g, small in enumerate(member):
        final[small] = g
    return final


def replay(X, lab, rounds=20, least=10, ridge=0.1):
    """Linear discriminant learned from the groups, repeated. Returns the labels of the rows
    and the weights and offsets of the last scores."""
    G = lab.max() + 1
    m = np.stack([X[lab == g].mean(0) for g in range(G)])
    for _ in range(rounds):
        n = np.bincount(lab, minlength=G)
        for g in range(G):
            if n[g] >= least:
                m[g] = X[lab == g].mean(0)
        E = X - m[lab]
        P = E.T @ E / (len(X) - G)
        P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
        A = np.linalg.solve(P, m.T).T
        c = -0.5 * (A * m).sum(1) + np.log(np.maximum(n, 1) / len(X))
        new = (X @ A.T + c).argmax(1)
        same = np.array_equal(new, lab)
        lab = new
        if same:
            break
    return lab, A, c


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = votes(Ztr, Zte, seed)
    a = cut(S, seed)
    lab, A, c = replay(Ztr, merge(Ztr, a)[a])
    # one row at a time, so that no result depends on the other test rows
    return lab, np.array([int((A @ x + c).argmax()) for x in Zte])

```

```
mean 0.9497, best so far 0.9280 on the same seeds: +0.0217 (standard error 0.0058; children better / worse: 31 / 10)
  rqa       0.9334  (+0.0388)
  autocorr  0.9659  (+0.0046)
time 33.4 s. Score calls left: 2.
```

## Summary

```
Built the current best (28 small groups, 20 vectors, merged to 7) followed by replay: a shared-covariance linear discriminant (10% diagonal ridge, size priors, at most 20 rounds, mean kept below 10 rows) learned from those groups; test rows use the final scores one by one. No tuning, one score call. Mean 0.9497 vs 0.9280 (+0.0217, SE 0.0058, children 31 better / 10 worse): rqa +0.039, autocorr +0.005 (at the noise limit). Guess, untested: in rqa the task borders are weighted sums of correlated features, which the discriminant captures and the Manhattan maps do not.
```

