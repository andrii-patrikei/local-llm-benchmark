# Symmetric non-negative factorisation replaces the k-means cut

In vote_links, form A = S / sqrt(rs_i * rs_j), where rs are the row sums of S. Start H (rows x 7) as the one-hot matrix of the current k-means labels plus 0.2, scaled so that H H^T has the same sum as A. Repeat 300 times: H = H * (0.5 + 0.5 * (A H) / (H (H^T H) + 1e-12)). The training group is argmax of H after dividing each column by its norm; a test row goes to the group with the largest mean vote T[row, members] / sqrt(mean(S[members, members])).

Why: The factorisation models every pairwise vote with non-negative memberships instead of assigning points in an eigenvector space, so it can draw the borders between rqa tasks differently from k-means.

## run_python does it run, how many rows move

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    start, _ = kmeans(unit_rows(U), 7, seed)
    rs = np.sqrt(np.maximum(S.sum(1), 1e-12))
    A = S / np.outer(rs, rs)
    H = np.eye(7)[start] + 0.2
    H *= np.sqrt(A.sum() / (H @ H.sum(0)).sum())
    for _ in range(300):
        H = H * (0.5 + 0.5 * (A @ H) / (H @ (H.T @ H) + 1e-12))
    lab = (H / np.maximum(np.linalg.norm(H, axis=0), 1e-12)).argmax(1)
    score = np.full((len(Zte), 7), -np.inf)
    for g in range(7):
        m = lab == g
        if m.any():
            score[:, g] = T[:, m].mean(1) / np.sqrt(max(S[np.ix_(m, m)].mean(), 1e-12))
    if __name__ == "__main__":
        print("sizes", np.bincount(lab, minlength=7).tolist(), "moved %d" % (lab != start).sum())
    return lab, score.argmax(1)


if __name__ == "__main__":
    import time, movement_lab as ml
    t = time.time()
    print(ml.score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)

```

```
script: scripts/step01.py
exit code: 0   time: 4.48 s
--- stdout ---
sizes [48, 50, 47, 64, 44, 52, 79] moved 2
sizes [48, 50, 53, 68, 48, 43, 74] moved 0
sizes [41, 51, 52, 70, 72, 54, 44] moved 8
sizes [48, 50, 52, 39, 71, 55, 69] moved 3
sizes [51, 44, 65, 44, 56, 73, 51] moved 1
sizes [53, 52, 78, 43, 64, 44, 50] moved 5
sizes [44, 51, 49, 46, 63, 76, 55] moved 2
sizes [44, 49, 44, 53, 79, 62, 53] moved 0
sizes [50, 65, 45, 44, 51, 79, 50] moved 3
{'rqa': 0.7962962962962963, 'mean': 0.7962962962962963} 4.365745544433594

```

## score symmetric NMF from k-means start instead of k-means cut

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    start, _ = kmeans(unit_rows(U), 7, seed)
    rs = np.sqrt(np.maximum(S.sum(1), 1e-12))
    A = S / np.outer(rs, rs)
    H = np.eye(7)[start] + 0.2
    H *= np.sqrt(A.sum() / (H @ H.sum(0)).sum())
    for _ in range(300):
        H = H * (0.5 + 0.5 * (A @ H) / (H @ (H.T @ H) + 1e-12))
    lab = (H / np.maximum(np.linalg.norm(H, axis=0), 1e-12)).argmax(1)
    score = np.full((len(Zte), 7), -np.inf)
    for g in range(7):
        m = lab == g
        if m.any():
            score[:, g] = T[:, m].mean(1) / np.sqrt(max(S[np.ix_(m, m)].mean(), 1e-12))
    if __name__ == "__main__":
        print("sizes", np.bincount(lab, minlength=7).tolist(), "moved %d" % (lab != start).sum())
    return lab, score.argmax(1)


if __name__ == "__main__":
    import time, movement_lab as ml
    t = time.time()
    print(ml.score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)

```

```
mean 0.8860, best so far 0.8872 on the same seeds: -0.0012 (standard error 0.0012; children better / worse: 4 / 8)
  rqa       0.8090  (-0.0017)
  autocorr  0.9630  (-0.0006)
time 31.8 s. Score calls left: 2.
```

## Summary

```
Built as specified: symmetric NMF of the normalised vote matrix started from the k-means labels, test rows by mean vote. Score -0.0012 (se 0.0012): no effect (rqa -0.002, autocorr -0.001). Tested on rqa seed 1: only 0 to 8 of about 384 training rows change group per fold. Guess: the k-means cut is already a fixed point of the factorisation, so the limit is in the vote matrix, not in how it is cut.
```

