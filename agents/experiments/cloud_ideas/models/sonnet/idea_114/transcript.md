# Soft winners give each vote some tolerance

In vote_links replace the single winner a, b by a membership row per segment: p_j = exp(-(d_j - d_min) / tau) over all nodes j, with d = dist(Z, W) and tau = 0.15 * mean of d_min over the training rows, each row divided by its sum. Build Q from C = links(Ztr, W) + diag(2 * sum of the training memberships per node) as before. Use S += P_train @ Q @ P_train.T / maps and T += P_test @ Q @ P_train.T / maps; everything else is unchanged.

Why: Many rqa segments lie almost equally near two or three nodes, so a hard winner turns noise into an all-or-nothing connection; a graded one passes the load over several joints.

## run_python runs, spread of memberships

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W), dist(Zte, W)
        tau = max(0.15 * a.min(1).mean(), 1e-9)
        P = np.exp(-(a - a.min(1, keepdims=True)) / tau)
        P /= P.sum(1, keepdims=True)
        Pt = np.exp(-(b - b.min(1, keepdims=True)) / tau)
        Pt /= Pt.sum(1, keepdims=True)
        C = links(Ztr, W) + np.diag(2.0 * P.sum(0))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        PQ = Q @ P.T
        S += P @ PQ / maps
        T += Pt @ PQ / maps
    S = (S + S.T) / 2
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


if __name__ == "__main__":
    import time, movement_lab as ml
    t = time.time()
    print(ml.score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)
    X = ml.load("rqa")[0]
    Z = np.clip(ml.standardize(X, X)[0], -2, 2)
    a = dist(Z, train_map(Z, 0, 7, passes=200))
    P = np.exp(-(a - a.min(1, keepdims=True)) / (0.15 * a.min(1).mean()))
    P /= P.sum(1, keepdims=True)
    print("mean largest membership %.2f, effective nodes %.1f" % (P.max(1).mean(), (1 / (P ** 2).sum(1)).mean()))
    print("groups", len(set(cluster(Z, Z[:5], 1)[0])))

```

```
script: scripts/step01.py
exit code: 0   time: 4.18 s
--- stdout ---
{'rqa': 0.8032407407407407, 'mean': 0.8032407407407407} 3.626041889190674
mean largest membership 0.81, effective nodes 1.6
groups 7

```

## score soft node memberships, tau = 0.15 mean best distance

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W), dist(Zte, W)
        tau = max(0.15 * a.min(1).mean(), 1e-9)
        P = np.exp(-(a - a.min(1, keepdims=True)) / tau)
        P /= P.sum(1, keepdims=True)
        Pt = np.exp(-(b - b.min(1, keepdims=True)) / tau)
        Pt /= Pt.sum(1, keepdims=True)
        C = links(Ztr, W) + np.diag(2.0 * P.sum(0))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        PQ = Q @ P.T
        S += P @ PQ / maps
        T += Pt @ PQ / maps
    S = (S + S.T) / 2
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


if __name__ == "__main__":
    import time, movement_lab as ml
    t = time.time()
    print(ml.score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)
    X = ml.load("rqa")[0]
    Z = np.clip(ml.standardize(X, X)[0], -2, 2)
    a = dist(Z, train_map(Z, 0, 7, passes=200))
    P = np.exp(-(a - a.min(1, keepdims=True)) / (0.15 * a.min(1).mean()))
    P /= P.sum(1, keepdims=True)
    print("mean largest membership %.2f, effective nodes %.1f" % (P.max(1).mean(), (1 / (P ** 2).sum(1)).mean()))
    print("groups", len(set(cluster(Z, Z[:5], 1)[0])))

```

```
mean 0.8840, best so far 0.8872 on the same seeds: -0.0032 (standard error 0.0019; children better / worse: 5 / 12)
  rqa       0.8021  (-0.0087)
  autocorr  0.9659  (+0.0023)
time 29.1 s. Score calls left: 2.
```

## Summary

```
Built soft memberships p=exp(-(d-dmin)/tau), tau=0.15 mean best distance, used for C diagonal, S and T. Score -0.0032 (se 0.0019): rqa -0.009, autocorr +0.002, no gain, slightly worse. Memberships spread over about 1.6 nodes. Guess: rqa borderline segments lie between tasks, so grading their votes blurs the groups further; the 20 maps already average out hard-winner noise.
```

